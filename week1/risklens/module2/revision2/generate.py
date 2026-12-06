"""Run selected prospective retrieval arm with original final generator/validator."""
import json,sys
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R),str(R.parent),str(R.parent.parent)]
from evaluate_retrieval import Retriever
from answering import LanguageModel
from answering_v2 import make_prompt
from grounded_engine import validate_render
from course_support import refusal_diagnostic

def main():
 r=Retriever();selection=json.loads((R/'selection.json').read_text())['payload'];retrieve=getattr(r,selection['method']);lm=LanguageModel('judge')
 gold=json.loads((R/'corpus_gold_v2.json').read_text())['payload']['gold'];unsupported=json.loads((R/'plan_v2.json').read_text())['payload']['refusal_cases']
 cases=[(g['id'],'gold',g['q']) for g in gold]+[(f'R2U{i+1}','unsupported',q) for i,q in enumerate(unsupported)]
 dest=R/'answers.jsonl';done={json.loads(s)['id'] for s in dest.read_text().splitlines()} if dest.exists() else set()
 with dest.open('a') as f:
  for ident,group,q in cases:
   if ident in done:continue
   hits=retrieve(q,4);out=lm.call(make_prompt(q,hits));answer,validation=validate_render(out['raw'],hits)
   row={'id':ident,'group':group,'question':q,'hits':hits,'answer':answer,**out,**validation,**refusal_diagnostic(answer,hits)}
   f.write(json.dumps(row)+'\n');f.flush();print(ident,validation['valid'],round(out['seconds'],1),flush=True)
if __name__=='__main__':main()
