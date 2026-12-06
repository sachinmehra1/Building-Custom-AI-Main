"""Measured development and frozen-test execution; no synthetic predictions."""
import os
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
import argparse,hashlib,json,platform,statistics,subprocess,time
from datetime import datetime,timezone
from pathlib import Path
from importlib.metadata import version
from PIL import Image
from course_support import freeze_record,stable_hash,inspection_metrics,image_id
from inspector import parse_note,inspect_v0
ROOT=Path(__file__).resolve().parent
E=ROOT/'evidence'

def read(p):return json.loads(p.read_text())
def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def utc():return datetime.now(timezone.utc).isoformat()
def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load_split():
    rec=read(E/'split_v1.json');assert stable_hash(rec['payload'])==rec['sha256']
    seen=set()
    for split,rows in rec['payload']['splits'].items():
        for r in rows:
            p=ROOT/r['path'];assert filehash(p)==r['file_sha256']
            with Image.open(p) as im:assert image_id(im)==r['image_id']
            assert r['image_id'] not in seen;seen.add(r['image_id'])
    return rec

def open_image(row,size):
    with Image.open(ROOT/row['path']) as im:im=im.convert('RGB')
    im.thumbnail((size,size),Image.Resampling.LANCZOS)
    return im

class Engine:
    def __init__(self):
        import torch
        from transformers import AutoProcessor,AutoModelForImageTextToText
        self.torch=torch
        torch.manual_seed(42)
        self.identity=read(E/'model_identity.json')
        self.device='mps' if torch.backends.mps.is_available() else 'cuda' if torch.cuda.is_available() else 'cpu'
        self.dtype=torch.float16 if self.device!='cpu' else torch.float32
        kw={'revision':self.identity['revision'],'cache_dir':str(ROOT/'model_cache'),'local_files_only':True}
        self.processor=AutoProcessor.from_pretrained(self.identity['model_id'],**kw)
        self.processor.image_processor.size={'longest_edge':read(E/'experiment_plan.json')['processor_longest_edge']}
        self.model=AutoModelForImageTextToText.from_pretrained(self.identity['model_id'],dtype=self.dtype,device_map={'':self.device},attn_implementation='sdpa',**kw).eval()
        self.env={'platform':platform.platform(),'machine':platform.machine(),'device':self.device,'dtype':str(self.dtype),'mps_high_watermark_ratio':os.environ.get('PYTORCH_MPS_HIGH_WATERMARK_RATIO','default'),'versions':{p:version(p) for p in ['torch','torchvision','transformers','pillow','huggingface_hub']},'processor':self.processor.image_processor.to_dict(),'model':self.identity,'do_sample':False,'batch_size':1,'hourly_price_usd':0.0,'price_assumption':'Existing local Mac: zero incremental cloud rental charge. Electricity, device depreciation and labor excluded; not a total economic cost estimate.'}
        self.last={}
    def sync(self):
        if self.device=='mps':self.torch.mps.synchronize()
        if self.device=='cuda':self.torch.cuda.synchronize()
    def ask(self,image,question,max_new_tokens=128,examples=None):
        msgs=[]
        for im,note in examples or []:
            msgs.extend([{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':question}]},{'role':'assistant','content':[{'type':'text','text':json.dumps(note)}]}])
        msgs.append({'role':'user','content':[{'type':'image','image':image},{'type':'text','text':question}]})
        inputs=self.processor.apply_chat_template(msgs,add_generation_prompt=True,tokenize=True,return_dict=True,return_tensors='pt')
        shapes={k:list(v.shape) for k,v in inputs.items() if hasattr(v,'shape')}
        length=int(inputs['input_ids'].shape[1])
        image_token=getattr(self.model.config,'image_token_id',None)
        visual=int((inputs['input_ids']==image_token).sum()) if image_token is not None else None
        inputs={k:v.to(self.device,dtype=self.dtype) if v.is_floating_point() else v.to(self.device) for k,v in inputs.items()}
        with self.torch.inference_mode():out=self.model.generate(**inputs,max_new_tokens=max_new_tokens,do_sample=False)
        raw=self.processor.decode(out[0,length:],skip_special_tokens=True).strip()
        self.last={'raw':raw,'input_tokens':length,'image_token_count':visual,'output_tokens':int(out.shape[1]-length),'processor_shapes':shapes,'resized_dimensions':list(image.size),'max_new_tokens':max_new_tokens}
        return raw

def evaluate(engine,rows,prompt,size,outpath,examples=None,baseline=False):
    if outpath.exists():raise RuntimeError('Refusing to overwrite '+str(outpath))
    records=[];started=utc()
    with outpath.with_suffix('.jsonl').open('x') as log:
        for r in rows:
            engine.sync();start=time.perf_counter();engine.last={}
            try:
                image=open_image(r,size)
                if baseline:note=inspect_v0(image,engine.ask)
                else:note=parse_note(engine.ask(image,prompt,examples=examples))
                record={'note':note,'prediction':note['verdict'].lower(),**engine.last}
            except Exception as exc:record={'prediction':'invalid','error':repr(exc),**engine.last}
            engine.sync();record.update({'image_id':r['image_id'],'path':r['path'],'truth':r['label'],'seconds':time.perf_counter()-start,'recorded_utc':utc()})
            records.append(record);log.write(json.dumps(record)+'\n');log.flush()
            print(outpath.stem,len(records),len(rows),record['prediction'],round(record['seconds'],2),flush=True)
    result={'started_utc':started,'finished_utc':utc(),'prompt':prompt,'longest_edge':size,'baseline':baseline,'environment':engine.env,'records':records,'metrics':inspection_metrics(records),'mean_seconds_per_image':statistics.mean(r['seconds'] for r in records),'mean_input_tokens':statistics.mean(r.get('input_tokens',0) for r in records),'estimated_cost_per_1000_usd':0.0}
    save(outpath,result);return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['dev','test']);a=parser.parse_args()
    split=load_split();rows=split['payload']['splits'];plan=read(E/'experiment_plan.json')
    engine=Engine()
    # Warm up outside measured rows, using a reserved exemplar only.
    engine.ask(open_image(rows['exemplars'][0],512),'Describe the visible object.',max_new_tokens=8);engine.sync()
    if a.phase=='dev':
        base_path=E/'dev_baseline.json'
        if not base_path.exists():evaluate(engine,rows['dev'],'Is this defective?',512,base_path,baseline=True)
        results=[]
        for variant in plan['prompts']:
            examples=[(open_image(r,512),note) for r,note in [(next(x for x in rows['exemplars'] if x['image_id']==ex['image_id']),ex['note']) for ex in variant.get('examples',[])]]
            path=E/('dev_'+variant['id']+'.json')
            result=read(path) if path.exists() else evaluate(engine,rows['dev'],variant['text'],512,path,examples)
            results.append((variant,result))
        # Predeclared tie-break: accuracy, fewer fallbacks, fewer input tokens, prompt order.
        if all(all(r.get('note',{}).get('fallback',False) for r in result['records']) for _,result in results):
            raise RuntimeError('All prompts produced only fallbacks; preserve study and do not test.')
        chosen,max_result=max(results,key=lambda vr:(vr[1]['metrics']['accuracy'],-sum(r.get('note',{}).get('fallback',False) for r in vr[1]['records']),-vr[1]['mean_input_tokens']))
        examples=[(open_image(next(x for x in rows['exemplars'] if x['image_id']==ex['image_id']),512),ex['note']) for ex in chosen.get('examples',[])]
        sizes=[]
        for size in plan['sizes']:
            path=E/f'resolution_{size}.json'
            res=read(path) if path.exists() else evaluate(engine,rows['dev'],chosen['text'],size,path,examples)
            sizes.append(res)
        best=max(sizes,key=lambda x:(x['metrics']['accuracy'],-x['mean_seconds_per_image']))
        selected={'prompt':chosen,'longest_edge':best['longest_edge'],'split_sha256':split['sha256'],'plan_sha256':stable_hash(plan),'implementation_sha256':{p:filehash(ROOT/p) for p in ['inspector.py','experiment.py']},'model':engine.identity,'selection_rule':plan['selection_rule'],'dev_accuracy':max_result['metrics']['accuracy'],'resolution_accuracy':best['metrics']['accuracy'],'test_exposed':False}
        freeze_record(E/'selection_v1.json',selected)
        print('SELECTED',json.dumps(selected),flush=True)
    else:
        selection=read(E/'selection_v1.json');s=selection['payload'];assert stable_hash(s)==selection['sha256']
        assert s['split_sha256']==split['sha256'] and s['plan_sha256']==stable_hash(plan)
        for p,h in s['implementation_sha256'].items():assert filehash(ROOT/p)==h
        variant=s['prompt'];examples=[(open_image(next(x for x in rows['exemplars'] if x['image_id']==ex['image_id']),512),ex['note']) for ex in variant.get('examples',[])]
        for name,baseline in [('baseline',True),('final',False)]:
            path=E/f'test_{name}.json'
            if path.exists():raise RuntimeError('Test already exposed. Reuse evidence; no unrecorded rerun.')
            evaluate(engine,rows['test'],'Is this defective?' if baseline else variant['text'],s['longest_edge'],path,examples if not baseline else None,baseline)
if __name__=='__main__':main()
