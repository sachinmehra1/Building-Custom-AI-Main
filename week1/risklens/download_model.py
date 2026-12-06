import json,os
from pathlib import Path
from huggingface_hub import HfApi,snapshot_download
root=Path(__file__).resolve().parent
model='HuggingFaceTB/SmolVLM-500M-Instruct'
revision=HfApi().model_info(model).sha
snapshot_download(model,revision=revision,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'],cache_dir=str(root/'model_cache'))
(root/'evidence/model_identity.json').write_text(json.dumps({'model_id':model,'revision':revision,'license':'apache-2.0','rationale':'Smaller 500M SmolVLM family checkpoint fits the available 8 GB Apple Silicon host. Official starter uses SmolVLM2-2.2B; baseline and improved arms here use the same smaller model. No fine-tuning; prompt-based adaptation only.'},indent=2))
print(model,revision)
