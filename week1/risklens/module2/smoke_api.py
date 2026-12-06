"""One actual public-API check, excluded from gold/refusal measurements."""
import json
from datetime import datetime,timezone
from api import rag_answer,format_evidence
from answering import E
question='What warranty duration is stated for the TS-400 toaster?'
answer,hits=rag_answer(question,k=4)
assert isinstance(answer,str) and len(hits)==4
assert all({'source','text','kind','score'}<=h.keys() for h in hits)
assert all('['+h['source']+']' in format_evidence(hits) for h in hits)
record={'recorded_utc':datetime.now(timezone.utc).isoformat(),'purpose':'Actual public API integration check; excluded from frozen benchmark scores.','question':question,'answer':answer,'hits':hits,'formatted_evidence':format_evidence(hits)}
with (E/'api_smoke.json').open('x') as out:json.dump(record,out,indent=2)
print(answer)
