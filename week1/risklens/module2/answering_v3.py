"""Declared model-only upgrade; same structured prompt and validated quote output."""
import json
from answering import LanguageModel,E,read,utc
from answering_v2 import make_prompt,RULES
from grounded_engine import validate_render
from course_support import refusal_diagnostic
class EvidenceEngine:
 def __init__(self):
  from retrieval import Retriever
  self.retriever=Retriever();self.lm=LanguageModel('judge');self.last={}
 def rag_answer(self,question,k=4):
  hits=self.retriever.retrieve(question,k);self.last=self.lm.call(make_prompt(question,hits));answer,validation=validate_render(self.last['raw'],hits);self.last.update(validation);return answer,hits
_engine=None
def rag_answer(question,k=4):
 global _engine
 if _engine is None:_engine=EvidenceEngine()
 return _engine.rag_answer(question,k)
def main():
 assert not (E/'answers_v3.jsonl').exists()
 engine=EvidenceEngine();records=[]
 groups=[('gold',[(g['id'],g['q']) for g in read('corpus_gold_v1.json')['payload']['gold']]),('unsupported',[(f'U{i+1:02d}',q) for i,q in enumerate(read('refusal_cases_v1.json')['payload'])])]
 with (E/'answers_v3.jsonl').open('x') as out:
  for group,items in groups:
   for ident,q in items:
    answer,hits=engine.rag_answer(q);row={'id':ident,'group':group,'question':q,'answer':answer,'hits':hits,**engine.last,**refusal_diagnostic(answer,hits)}
    records.append(row);out.write(json.dumps(row)+'\n');out.flush();print(ident,len(records),row['valid'],row['model_refusal'],round(row['seconds'],2),flush=True)
 with (E/'answers_v3.json').open('x') as out:json.dump({'environment':engine.lm.env,'selection':read('retrieval_selection.json'),'rules':RULES,'records':records,'format':'Model-selected exact quotations plus validated source attribution; 4B model used for generation and subsequent judging, so judge is not independent.'},out,indent=2)
if __name__=='__main__':main()
