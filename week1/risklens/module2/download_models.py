from pathlib import Path
import json
from huggingface_hub import snapshot_download
R=Path(__file__).resolve().parent
models={'embedder':{'id':'BAAI/bge-small-en-v1.5','revision':'5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'},'generator':{'id':'mlx-community/Qwen2.5-1.5B-Instruct-4bit','revision':'8b403126fc14f14cfc99bb4cfa72ecbc129ea677'},'judge':{'id':'mlx-community/Qwen3-4B-Instruct-2507-4bit','revision':'50d427756c6b1b2fe0c0a10f67fbda1fc8e82c1b'}}
(R/'evidence/model_identities.json').write_text(json.dumps(models,indent=2))
for role,m in models.items():
 p=snapshot_download(m['id'],revision=m['revision'],cache_dir=R/'model_cache',allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja','1_Pooling/*'],max_workers=2)
 print(role,p,flush=True)
