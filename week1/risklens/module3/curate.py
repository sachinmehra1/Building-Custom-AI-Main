"""Executed deterministic curation; freezes evaluation BEFORE any training."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import json,sys,random,hashlib,re
from collections import Counter
from pathlib import Path
import numpy as np
import torch
R=Path(__file__).resolve().parent;E=R/'evidence';sys.path.insert(0,str(R.parent))
from course_support import format_ok,freeze_record

def main():
 torch.set_num_threads(1)
 from sentence_transformers import SentenceTransformer
 raw=[json.loads(s) for s in (E/'teacher_raw_v2.jsonl').read_text().splitlines()];assert len(raw)>=150
 removed=[];valid=[];edits=[]
 audit=json.loads((E/'teacher_sample_audit.json').read_text());manual_reject=set(audit['reject_ids'])
 for original in raw:
  r=dict(original)
  if r['scenario_kind'].startswith('explicitly fictional'):
   revised=re.sub(r'consumer (report|observation|note)', 'authored scenario note',r['output'],flags=re.I)
   if revised!=r['output']:
    r['teacher_original_output']=r['output'];r['output']=revised;r['curation_edit']='Correct provenance wording only: authored scenario is not a consumer report'
    edits.append({'id':r['id'],'reason':r['curation_edit']})
  reason=None
  if r['id'] in manual_reject:reason='Codex-assisted source audit: '+audit['findings'][r['id']]
  elif r['scenario_kind'].startswith('explicitly fictional') and re.search(r'frayed|burn mark|power cord appears damaged|dark mark.*electrical',r['input'],re.I) and re.search(r'\*\*Severity:\*\*\s*LOW',r['output']):reason='Conservative curation: LOW triage for explicit electrical-damage scenario'
  elif not format_ok(r['output']):reason='required report structure/severity invalid'
  elif r['finish_reason']!='stop':reason='generation truncated'
  elif not any(w in r['output'].lower() for w in ['not established','unknown','cannot','may','could','possible','unclear','insufficient','not confirmed','not determined']):reason='no explicit uncertainty marker: conservative review filter'
  if reason:removed.append({'id':r['id'],'stage':'quality','reason':reason})
  else:valid.append(r)
 ids=json.loads((R.parent/'module2/evidence/model_identities.json').read_text())['embedder']
 path=R.parent/'module2/model_cache'/('models--'+ids['id'].replace('/','--'))/'snapshots'/ids['revision']
 model=SentenceTransformer(str(path),device='cpu',local_files_only=True);model.max_seq_length=512
 lengths=[len(model.tokenizer(r['input'],truncation=False)['input_ids']) for r in valid]
 assert max(lengths)<=512,'Do not silently truncate similarity text; declare revised method'
 vectors=model.encode([r['input'] for r in valid],normalize_embeddings=True,batch_size=8,show_progress_bar=False)
 kept=[]
 for i,r in enumerate(valid):
  scores=vectors[kept]@vectors[i] if kept else np.array([])
  if len(scores) and float(scores.max())>.90:removed.append({'id':r['id'],'stage':'dedup','nearest_id':valid[kept[int(scores.argmax())]]['id'],'cosine':float(scores.max())})
  else:kept.append(i)
 assert len(kept)>=45,'Insufficient diverse rows; preserve run and generate new data version'
 order=kept.copy();random.Random(42).shuffle(order)
 test=order[:25];val=order[25:35];candidates=order[35:]
 freeze_record(E/'test_frozen_v1.json',{'rows':[valid[i] for i in test],'seed':42,'selection':'seeded shuffle after documented quality/dedup, before training','raw_sha256':hashlib.sha256((E/'teacher_raw_v2.jsonl').read_bytes()).hexdigest()})
 train=[];neighbors=[]
 for i in candidates:
  s=vectors[test]@vectors[i];j=int(s.argmax());value=float(s[j]);neighbors.append({'train_id':valid[i]['id'],'test_id':valid[test[j]]['id'],'cosine':value})
  if value>.90:removed.append({'id':valid[i]['id'],'stage':'decontamination','cosine':value})
  else:train.append(i)
 assert train
 maximum=float(np.max(vectors[train]@vectors[test].T));assert maximum<=.90
 data={'train':[valid[i] for i in train],'validation':[valid[i] for i in val],'test':[valid[i] for i in test]}
 freeze_record(E/'data_v1.json',data)
 card={'teacher_model':json.loads((E/'teacher_identity.json').read_text())['payload']['model']['id'],'teacher_revision_and_settings':json.loads((E/'teacher_identity.json').read_text())['payload'],'embedding_model_revision_and_method':{'model':ids,'text':'complete make_input string, no target, no query prefix','method':'L2-normalized vectors, dot product cosine, CPU float32','max_token_length':max(lengths),'truncation':False},'frozen_split_record':'test_frozen_v1.json and pretraining Git commit','generation_strategy':'120 real review contexts with authored inconclusive notes plus 60 explicitly fictional product defect scenarios; actual teacher reports, no template targets. Teacher and evaluator share lineage; no human-ground-truth claim.','n_raw':len(raw),'n_rejected_quality':sum(r['stage']=='quality' for r in removed),'dedup_threshold':.90,'n_after_dedup':len(kept),'n_dropped_decontamination':sum(r['stage']=='decontamination' for r in removed),'max_train_test_similarity':maximum,'n_train':len(train),'n_test':25,'n_validation':10,'limitations':'Similarity is a heuristic; related facts/teacher style remain. Source observations are not validated diagnoses. Review filter is automated and supplemented by a Codex-assisted sample audit, not independent human annotation.'}
 card['severity_counts_by_split']={k:dict(Counter(re.search(r'\*\*Severity:\*\*\s*(\w+)',r['output']).group(1) for r in v)) for k,v in data.items()}
 card['assisted_sample_audit']=audit
 card['target_provenance_edit_count']=len(edits)
 card['target_edit_policy']='For explicitly fictional notes only, replace consumer report/observation/note with authored scenario note. Preserve teacher_original_output and original raw response; no factual report content invented.'
 freeze_record(E/'dataset_card_v1.json',card);freeze_record(E/'cleaning_v1.json',{'removed':removed,'target_provenance_edits':edits,'nearest_train_test':neighbors,'retained_ids':{k:[r['id'] for r in v] for k,v in data.items()}})
 (R/'data').mkdir(exist_ok=True)
 for key,name in [('train','train'),('validation','valid')]:
  (R/'data'/f'{name}.jsonl').write_text(''.join(json.dumps({'messages':[{'role':'user','content':r['input']},{'role':'assistant','content':r['output']}]})+'\n' for r in data[key]))
 print(json.dumps(card,indent=2))
if __name__=='__main__':main()
