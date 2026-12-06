"""Freeze provenance and disjoint MVTec bottle data before model experiments."""
import hashlib, json, random, urllib.request
from pathlib import Path
from PIL import Image
from course_support import image_id, freeze_record
ROOT=Path(__file__).resolve().parent
DATASET='TheoM55/mvtec_anomaly_detection'
def get(url):
    with urllib.request.urlopen(url, timeout=120) as r: return r.read()
def main():
    if (ROOT/'evidence/split_v1.json').exists():
        print('Existing frozen split retained'); return
    info=json.loads(get('https://huggingface.co/api/datasets/'+DATASET))
    rev=info['sha']
    files=[x['rfilename'] for x in info['siblings']]
    good=sorted(p for p in files if p.startswith('images/train/bottle/good/') and p.endswith('.png'))
    bad=sorted(p for p in files if p.startswith('images/test/bottle/') and '/good/' not in p and p.endswith('.png'))
    rng=random.Random(42); rng.shuffle(good); rng.shuffle(bad)
    splits={'test':[],'dev':[],'exemplars':[]}
    for label,paths in [('good',good),('defective',bad)]:
        assert len(paths)>=35
        for i,p in enumerate(paths[:35]):
            split='test' if i<20 else 'dev' if i<30 else 'exemplars'
            target=ROOT/'data'/p; target.parent.mkdir(parents=True,exist_ok=True)
            url=f'https://huggingface.co/datasets/{DATASET}/resolve/{rev}/{p}'
            payload=get(url); target.write_bytes(payload)
            with Image.open(target) as im: ident=image_id(im); size=list(im.size)
            splits[split].append({'path':'data/'+p,'source_path':p,'label':label,'image_id':ident,'file_sha256':hashlib.sha256(payload).hexdigest(),'size':size,'source_url':url})
            print(split,label,p,flush=True)
    ids=[r['image_id'] for rows in splits.values() for r in rows]; assert len(ids)==len(set(ids))
    payload={'seed':42,'dataset':DATASET,'revision':rev,'category':'bottle','selection':'Sorted paths, independent sequential shuffles per class with random.Random(42); first 20/class test, next 10/class dev, next 5/class exemplars. Good from official train; defective from official test. No masks. This is a course subset, not full benchmark.','splits':splits,'counts':{k:{c:sum(r['label']==c for r in v) for c in ['good','defective']} for k,v in splits.items()}}
    freeze_record(ROOT/'evidence/split_v1.json',payload)
    print(json.dumps(payload,indent=2))
if __name__=='__main__': main()
