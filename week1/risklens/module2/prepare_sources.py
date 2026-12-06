"""Collect actual review provenance and unchanged official documents, before indexing."""
import ast,json,hashlib,sys
from pathlib import Path
from datetime import datetime,timezone
import requests
from huggingface_hub import HfApi
R=Path(__file__).resolve().parent; E=R/'evidence'
sys.path.insert(0,str(R.parent))
from course_support import freeze_record
api=HfApi();dataset='McAuley-Lab/Amazon-Reviews-2023';rev=api.dataset_info(dataset).sha
url=f'https://huggingface.co/datasets/{dataset}/resolve/{rev}/raw/review_categories/Appliances.jsonl'
rows=[];seen=set()
with requests.get(url,stream=True,timeout=90) as response:
 response.raise_for_status()
 for i,line in enumerate(response.iter_lines()):
  if i>=20000:break
  ex=json.loads(line);text=ex.get('text') or '';text=text.strip()
  if 200<len(text)<800 and text not in seen:
   seen.add(text);rows.append({'source':f'review_{len(rows):03d}','kind':'review','text':text,'provenance':{'dataset':dataset,'revision':rev,'url':url,'source_row':i,'parent_asin':ex.get('parent_asin'),'timestamp':ex.get('timestamp'),'rating':ex.get('rating'),'title':ex.get('title'),'text_sha256':hashlib.sha256(text.encode()).hexdigest()}})
  if len(rows)==120:break
assert len(rows)==120
freeze_record(E/'reviews_v1.json',{'reviews':rows,'selection':'First 120 unique texts with 200 < stripped character length < 800; maximum 20,000 source rows. No retrieval-based selection.','scanned_rows':i+1})
nb=json.loads((R.parent/'reference/capstone_starter.ipynb').read_text())
for c in nb['cells']:
 src=''.join(c['source'])
 if src.startswith('# ⚙️ GIVEN · CAPSTONE_DOCS'):
  tree=ast.parse(src)
  docs=ast.literal_eval(next(x.value for x in tree.body if isinstance(x,ast.Assign)))
  (E/'official_docs.json').write_text(json.dumps(docs,indent=2))
 if src.startswith('baseline_index, baseline_vectors = build_index'):(R/'retrieve_v0_reference.py').write_text(src)
print('Saved',len(rows),'real reviews from',rev,'scanned',i+1)
