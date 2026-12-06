import os
os.environ['OMP_NUM_THREADS']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import sys,json,re,hashlib
from pathlib import Path
import numpy as np,torch
R=Path(__file__).resolve().parent;sys.path[:0]=[str(R.parent),str(R.parent.parent)]
from course_support import freeze_record,recall_table
from retrieval import model_path
from sentence_transformers import SentenceTransformer
class Retriever:
 def __init__(self,build=False):
  torch.set_num_threads(1);f=json.loads((R/'corpus_gold_v2.json').read_text());self.corpus=f['payload']['corpus'];self.by={d['source']:d for d in self.corpus}
  self.model=SentenceTransformer(str(model_path('embedder')),device='cpu',local_files_only=True)
  if build:
   assert not (R/'vectors.npy').exists()
   self.vec=self.model.encode([d['text'] for d in self.corpus],normalize_embeddings=True,batch_size=8);np.save(R/'vectors.npy',self.vec)
   freeze_record(R/'index_manifest.json',{'corpus_gold_sha256':f['sha256'],'vectors_sha256':hashlib.sha256((R/'vectors.npy').read_bytes()).hexdigest(),'method':'BGE normalized full-source dense vectors; same baseline definition as v1','links':{d['source']:d.get('provenance',{}).get('link') for d in self.corpus if d.get('provenance',{}).get('link')}})
  else:self.vec=np.load(R/'vectors.npy')
 def dense(self,q,k,prefix=False):
  x=self.model.encode([('Represent this sentence for searching relevant passages: ' if prefix else '')+q],normalize_embeddings=True)[0];s=self.vec@x;order=np.argsort(-s,kind='stable')[:k]
  return [{**self.corpus[int(i)],'score':float(s[i])} for i in order]
 def baseline(self,q,k=4):return self.dense(q,k)
 def prefixed(self,q,k=4):return self.dense(q,k,True)
 def linked(self,q,k=4):
  # Match explicit code tokens in source text; no evaluation labels available here.
  codes=set(re.findall(r'\b[A-Z]{2}\d{2}\b',q));seeds=[d for d in self.corpus if d['source'].startswith('bulletin_') and any(re.search(r'\b'+re.escape(code)+r'\b',d['text']) for code in codes)]
  hits=[];seen=set()
  def add(d,score,reason):
   if d['source'] not in seen:seen.add(d['source']);hits.append({**d,'score':score,'retrieval_reason':reason})
  for d in seeds:
   add(d,2.,'exact service code in bulletin text')
   link=d.get('provenance',{}).get('link')
   if link in self.by:add(self.by[link],1.5,'explicit one-hop source link from '+d['source'])
  for d in self.dense(q,len(self.corpus)):add(d,d['score'],'dense fill')
  return hits[:k]
def main():
 r=Retriever(build=True);gold=json.loads((R/'corpus_gold_v2.json').read_text())['payload']['gold'];out={}
 for name in ['baseline','prefixed','linked']:
  table,records=recall_table(getattr(r,name),gold);out[name]={'table':table,'records':records};print(name,table,flush=True)
 freeze_record(R/'retrieval_results.json',out)
 choice='linked' if out['linked']['table']['recall@4']>out['baseline']['table']['recall@4'] else 'baseline'
 freeze_record(R/'selection.json',{'method':choice,'improved':choice=='linked','reason':'predeclared strict recall@4 comparison on same frozen v2 questions; original v1 remains unchanged'})
if __name__=='__main__':main()
