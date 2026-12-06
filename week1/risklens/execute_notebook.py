"""Execute the evidence-review cells and save their genuine outputs."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parent
path=ROOT/'RiskLens_Module1.ipynb'
nb=nbformat.read(path,as_version=4)
NotebookClient(nb,timeout=180,kernel_name='risklens-review',resources={'metadata':{'path':str(ROOT)}}).execute()
nbformat.validate(nb)
assert not any(o.get('output_type')=='error' for c in nb.cells for o in c.get('outputs',[]))
nbformat.write(nb,path)
report={'completed_utc':datetime.now(timezone.utc).isoformat(),'execution_mode':'Saved-evidence replay and verification; no fresh test inference.','executed_code_cells':sum(c.cell_type=='code' and c.execution_count is not None for c in nb.cells),'embedded_images':sum('image/png' in o.get('data',{}) for c in nb.cells for o in c.get('outputs',[])),'notebook_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
(ROOT/'evidence'/'notebook_execution.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
