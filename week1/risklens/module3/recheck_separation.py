"""Independent replay of frozen train/test embedding separation; never edits membership."""
import os
os.environ['OMP_NUM_THREADS']='1';os.environ['TOKENIZERS_PARALLELISM']='false'
import json,sys
from pathlib import Path
import numpy as np,torch
from sentence_transformers import SentenceTransformer
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent))
from course_support import freeze_record

def main():
 torch.set_num_threads(1)
 data=json.loads((R/'evidence/data_v1.json').read_text())['payload']
 identity=json.loads((R.parent/'module2/evidence/model_identities.json').read_text())['embedder']
 path=R.parent/'module2/model_cache'/('models--'+identity['id'].replace('/','--'))/'snapshots'/identity['revision']
 model=SentenceTransformer(str(path),device='cpu',local_files_only=True);model.max_seq_length=512
 vectors={k:model.encode([r['input'] for r in data[k]],normalize_embeddings=True,batch_size=8) for k in ['train','test']}
 scores=vectors['train']@vectors['test'].T;i,j=np.unravel_index(scores.argmax(),scores.shape);maximum=float(scores[i,j]);assert maximum<=.90
 card=json.loads((R/'evidence/dataset_card_v1.json').read_text())['payload'];assert abs(maximum-card['max_train_test_similarity'])<1e-6
 freeze_record(R/'evidence/separation_replay.json',{'maximum':maximum,'train_id':data['train'][int(i)]['id'],'test_id':data['test'][int(j)]['id'],'shape':list(scores.shape),'method':'Independent CPU rerun of pinned normalized full-input embeddings; no targets, no split changes'})
 print(maximum)
if __name__=='__main__':main()
