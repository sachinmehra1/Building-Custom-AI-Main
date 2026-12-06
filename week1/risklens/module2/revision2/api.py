"""Selected revision-2 handoff; returns actual hits and validated source quotations."""
import json,sys
from pathlib import Path
R=Path(__file__).resolve().parent
sys.path[:0]=[str(R),str(R.parent),str(R.parent.parent)]
from evaluate_retrieval import Retriever
from answering import LanguageModel,context as format_evidence
from answering_v2 import make_prompt
from grounded_engine import validate_render
_retriever=None
_model=None
last_result=None

def retrieve(query,k=4):
 global _retriever
 if not isinstance(k,int) or not 1<=k:raise ValueError('k must be a positive integer')
 if _retriever is None:_retriever=Retriever()
 method=json.loads((R/'selection.json').read_text())['payload']['method']
 return getattr(_retriever,method)(query,k)

def rag_answer(question,k=4):
 global _model,last_result
 hits=retrieve(question,k)
 if _model is None:_model=LanguageModel('judge')
 raw=_model.call(make_prompt(question,hits))
 answer,validation=validate_render(raw['raw'],hits)
 last_result={'question':question,'answer':answer,'hits':hits,**raw,**validation}
 return answer,hits
