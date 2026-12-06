"""Final source/span validation over actual model-selected quotations."""
import json,re,hashlib
from answering_v2 import REFUSAL,make_prompt
from answering import LanguageModel,E,read,utc
from course_support import refusal_diagnostic

def validate_render(raw,hits):
 corrections=[]
 try:
  s=re.sub(r'^```(?:json)?\s*','',raw.strip());s=re.sub(r'\s*```$','',s);obj=json.loads(s)
  assert type(obj['refusal']) is bool and isinstance(obj['claims'],list),'invalid schema'
  if obj['refusal']:
   assert obj['claims']==[],'refusal must not contain claims'
   return REFUSAL,{'valid':True,'model_refusal':True,'claims':[],'validation_fallback':False,'corrections':[]}
  assert 1<=len(obj['claims'])<=4,'need 1–4 claims'
  by_id={h['source']:h for h in hits};claims=[];lines=[]
  for c in obj['claims']:
   source,quote=c['source'],c['quote'];assert isinstance(source,str),'non-string source'
   original=source
   if source.startswith('[') and source.endswith(']'):
    source=source[1:-1];corrections.append({'kind':'bracket_normalization','from':original,'to':source})
   assert isinstance(quote,str) and quote.strip(),'empty quote'
   if source not in by_id or quote not in by_id[source]['text']:
    matches=[h['source'] for h in hits if quote in h['text']]
    assert len(matches)==1,'quote has no unique exact supporting passage'
    corrections.append({'kind':'unique_exact_span_source_repair','from':source,'to':matches[0],'quote':quote});source=matches[0]
   kind='One reviewer reports' if by_id[source]['kind']=='review' else 'The course document states'
   lines.append(f'{kind}: “{quote}” [{source}]');claims.append({'source':source,'quote':quote})
  return '\n\n'.join(lines),{'valid':True,'model_refusal':False,'claims':claims,'validation_fallback':False,'corrections':corrections}
 except Exception as exc:return REFUSAL,{'valid':False,'model_refusal':None,'claims':[],'validation_fallback':True,'validation_error':str(exc),'corrections':corrections}
class EvidenceEngine:
 def __init__(self):
  from retrieval import Retriever
  self.retriever=Retriever();self.lm=LanguageModel('generator');self.last={}
 def rag_answer(self,question,k=4):
  hits=self.retriever.retrieve(question,k);self.last=self.lm.call(make_prompt(question,hits));answer,validation=validate_render(self.last['raw'],hits);self.last.update(validation);return answer,hits
_engine=None
def rag_answer(question,k=4):
 global _engine
 if _engine is None:_engine=EvidenceEngine()
 return _engine.rag_answer(question,k)
def finalize_saved():
 original=read('answers_v2.json');records=[]
 for row in original['records']:
  answer,validation=validate_render(row['raw'],row['hits'])
  new={k:v for k,v in row.items() if k not in ['valid','model_refusal','claims','validation_fallback','validation_error','answer','phrase_match','unknown_citations','meaningful_refusal','claim_support']}
  new.update({'original_v2_answer':row['answer'],'answer':answer,**validation,**refusal_diagnostic(answer,row['hits'])});records.append(new)
 result={**original,'records':records,'postprocessing_recorded_utc':utc(),'source_results_sha256':hashlib.sha256((E/'answers_v2.json').read_bytes()).hexdigest(),'postprocessor_sha256':hashlib.sha256(__file__.encode()).hexdigest() if False else hashlib.sha256(open(__file__,'rb').read()).hexdigest(),'format':'Model-selected exact quotes; deterministic source-ID bracket normalization and unique exact-span source repair; all original replies and v2 outputs retained. No new model inference.'}
 with (E/'answers_final.json').open('x') as f:json.dump(result,f,indent=2)
 print('Final answer records:',len(records),'validation fallbacks:',sum(r['validation_fallback'] for r in records),'corrected:',sum(bool(r['corrections']) for r in records))
if __name__=='__main__':finalize_saved()
