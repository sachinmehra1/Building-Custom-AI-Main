from pathlib import Path
from huggingface_hub import HfApi,snapshot_download
import json
root=Path(__file__).resolve().parent
model='mlx-community/Qwen2-VL-2B-Instruct-4bit'
p=root/'evidence/model_identity_mlx.json'
rev=json.loads(p.read_text())['revision'] if p.exists() else HfApi().model_info(model).sha
path=snapshot_download(model,revision=rev,allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.jinja'],cache_dir=str(root/'model_cache'))
p.write_text(json.dumps({'model_id':model,'revision':rev,'base_model':'Qwen/Qwen2-VL-2B-Instruct','quantization':'4-bit community conversion; inspect config.json for group size and quantized layers','license':'apache-2.0','runtime':'mlx-vlm','rationale':'The official 2.2B SmolVLM2 failed to load within the 8 GB host memory. Use a small quantized VLM with the Mac-native runtime; evaluate baseline and final with this identical checkpoint. No task-specific training.'},indent=2))
print(path,flush=True)
