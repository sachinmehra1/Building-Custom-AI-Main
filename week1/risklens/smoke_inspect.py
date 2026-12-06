"""Exercise the public inspector once on a reserved exemplar, after evaluation."""
from datetime import datetime,timezone
import json
from PIL import Image
from deployment import inspect
from experiment import ROOT,E,read
row=read(E/'split_v1.json')['payload']['splits']['exemplars'][0]
with Image.open(ROOT/row['path']) as image:
    note=inspect(image)
assert note['verdict'] in ('GOOD','DEFECTIVE')
assert note['description'].strip()
result={'recorded_utc':datetime.now(timezone.utc).isoformat(),'purpose':'Public inspect(image) integration smoke check, not evaluation or training.','image_id':row['image_id'],'path':row['path'],'note':note}
with (E/'public_inspector_smoke.json').open('x') as f:json.dump(result,f,indent=2)
print(json.dumps(result,indent=2))
