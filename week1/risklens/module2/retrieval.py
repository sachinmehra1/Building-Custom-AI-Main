"""Exact official baseline, prefixed dense retrieval and fixed BM25/RRF upgrade."""
import json,sys,re,math,hashlib,time,platform
from collections import Counter
from pathlib import Path
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
R=Path(__file__).resolve().parent;E=R/'evidence';sys.path.insert(0,str(R.parent))
from course_support import stable_hash,freeze_record,recall_table,validate_corpus_gold
BGE_PREFIX='Represent this sentence for searching relevant passages: '
def read(name):return json.loads((E/name).read_text())
def model_path(role):
 m=read('model_identities.json')[role]
 return R/'model_cache'/('models--'+m['id'].replace('/','--'))/'snapshots'/m['revision']
def tokens(s):return re.findall(r'[a-z0-9]+(?:-[a-z0-9]+)*',s.lower())
class Retriever:
 def __init__(self,build=False):
  frozen=read('corpus_gold_v1.json');assert stable_hash(frozen['payload'])==frozen['sha256']
  self.corpus=frozen['payload']['corpus']
  self.embedder=SentenceTransformer(str(model_path('embedder')),device='cpu',local_files_only=True)
  self.embedder.max_seq_length=512
  self.index_path=E/'index.faiss'
  if build:
   assert not self.index_path.exists(),'Index exists; do not silently rebuild'
   started=time.time()
   self.vectors=np.ascontiguousarray(self.embedder.encode([d['text'] for d in self.corpus],normalize_embeddings=True,batch_size=16,show_progress_bar=False),dtype=np.float32)
   assert self.vectors.shape==(len(self.corpus),384) and np.isfinite(self.vectors).all()
   self.index=faiss.IndexFlatIP(384);self.index.add(self.vectors);faiss.write_index(self.index,str(self.index_path))
   lengths=[len(self.embedder.tokenizer(d['text'],truncation=False)['input_ids']) for d in self.corpus]
   freeze_record(E/'index_manifest.json',{'corpus_gold_sha256':frozen['sha256'],'model':read('model_identities.json')['embedder'],'index_sha256':hashlib.sha256(self.index_path.read_bytes()).hexdigest(),'shape':list(self.vectors.shape),'normalization':'unit L2; inner product is cosine','max_seq_length':512,'source_token_lengths':lengths,'truncated_sources':[d['source'] for d,n in zip(self.corpus,lengths) if n>512],'build_seconds':time.time()-started,'chunking':'one intact source per passage; no overlap','platform':platform.platform()})
  else:
   manifest=read('index_manifest.json')['payload'];assert manifest['corpus_gold_sha256']==frozen['sha256']
   assert hashlib.sha256(self.index_path.read_bytes()).hexdigest()==manifest['index_sha256']
   self.index=faiss.read_index(str(self.index_path))
  self.tf=[Counter(tokens(d['text'])) for d in self.corpus];self.lengths=np.array([sum(x.values()) for x in self.tf]);self.avg=float(self.lengths.mean())
  self.df=Counter(t for tf in self.tf for t in tf)
 def dense(self,query,k,prefix=False):
  if type(k) is not int or k<1:raise ValueError('k must be a positive integer')
  q=np.ascontiguousarray(self.embedder.encode([(BGE_PREFIX if prefix else '')+query],normalize_embeddings=True),dtype=np.float32)
  scores,ids=self.index.search(q,min(k,len(self.corpus)))
  return [{**self.corpus[int(i)],'score':float(s)} for s,i in zip(scores[0],ids[0]) if i>=0]
 def retrieve_v0(self,query,k=4):return self.dense(query,k,False)
 def prefixed(self,query,k=4):return self.dense(query,k,True)
 def bm25(self,query):
  scores=np.zeros(len(self.corpus));n=len(scores)
  for term in set(tokens(query)):
   df=self.df.get(term,0)
   if not df:continue
   idf=math.log(1+(n-df+.5)/(df+.5))
   for i,tf in enumerate(self.tf):
    freq=tf.get(term,0)
    scores[i]+=idf*freq*2.5/(freq+1.5*(1-.75+.75*self.lengths[i]/self.avg))
  return scores
 def hybrid(self,query,k=4):
  if type(k) is not int or k<1:raise ValueError('k must be a positive integer')
  dense=self.prefixed(query,len(self.corpus));bm=self.bm25(query)
  ranks={h['source']:i+1 for i,h in enumerate(dense)}
  lex_order=sorted(range(len(self.corpus)),key=lambda i:(-bm[i],i));lex={i:rank+1 for rank,i in enumerate(lex_order) if bm[i]>0}
  scores=[1/(10+ranks[d['source']])+(1/(10+lex[i]) if i in lex else 0) for i,d in enumerate(self.corpus)]
  order=sorted(range(len(scores)),key=lambda i:(-scores[i],i))[:k]
  return [{**self.corpus[i],'score':float(scores[i]),'dense_rank':ranks[self.corpus[i]['source']],'bm25_score':float(bm[i]),'lexical_rank':lex.get(i)} for i in order]
 def retrieve(self,query,k=4):return getattr(self,read('retrieval_selection.json')['payload']['method'])(query,k)

def main():
 frozen=read('corpus_gold_v1.json');p=frozen['payload'];validate_corpus_gold(p['corpus'],p['gold'],read('official_docs.json'))
 r=Retriever(build=True);all_results={}
 for arm in ['retrieve_v0','prefixed','hybrid']:
  start=time.perf_counter();table,hits=recall_table(getattr(r,arm),p['gold'])
  all_results[arm]={'table':table,'records':hits,'seconds':time.perf_counter()-start}
  print(arm,table,flush=True)
 with (E/'retrieval_results.json').open('x') as f:json.dump(all_results,f,indent=2)
 chosen=max(all_results,key=lambda name:all_results[name]['table']['recall@4'])
 freeze_record(E/'retrieval_selection.json',{'method':chosen,'recall@4':all_results[chosen]['table']['recall@4'],'baseline_recall@4':all_results['retrieve_v0']['table']['recall@4'],'improved':all_results[chosen]['table']['recall@4']>all_results['retrieve_v0']['table']['recall@4'],'corpus_gold_sha256':frozen['sha256'],'index_sha256':read('index_manifest.json')['payload']['index_sha256'],'implementation_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'selection_protocol':read('plan_v1.json')['payload']['selection']})
if __name__=='__main__':main()
