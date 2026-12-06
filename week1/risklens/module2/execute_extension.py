"""Execute only the appended Module 2 cells, retaining Module 1 outputs unchanged."""
import json,hashlib
from datetime import datetime,timezone
from pathlib import Path
import nbformat
from nbclient import NotebookClient
R=Path(__file__).resolve().parent;E=R/'evidence';p=R.parent/'RiskLens_Module1.ipynb'
book=nbformat.read(p,as_version=4);plan=json.loads((E/'notebook_extension_plan.json').read_text());n=plan['preserved_stage1_cells']
assert hashlib.sha256(json.dumps(book.cells[:n],sort_keys=True).encode()).hexdigest()==plan['preserved_cells_sha256']
extension=nbformat.v4.new_notebook(cells=book.cells[n:],metadata=book.metadata)
NotebookClient(extension,timeout=180,kernel_name='risklens-review',resources={'metadata':{'path':str(R.parent)}}).execute()
assert not any(o.get('output_type')=='error' for c in extension.cells for o in c.get('outputs',[]))
book.cells=book.cells[:n]+extension.cells;nbformat.validate(book);nbformat.write(book,p)
report={'executed_utc':datetime.now(timezone.utc).isoformat(),'mode':'Module 2 saved-evidence replay only; no new model inference. Module 1 cells and outputs preserved unchanged.','executed_stage2_code_cells':sum(c.cell_type=='code' for c in extension.cells),'preserved_stage1_cells':n,'preserved_stage1_cells_sha256':plan['preserved_cells_sha256'],'notebook_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(E/'notebook_execution.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
