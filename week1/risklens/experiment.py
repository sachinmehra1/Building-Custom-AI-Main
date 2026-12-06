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
        import mlx.core as mx
        from mlx_vlm import load,generate
        from mlx_vlm.utils import prepare_inputs,should_add_special_tokens
        self.mx=mx;self.generate=generate;self.prepare_inputs=prepare_inputs;self.should_add_special_tokens=should_add_special_tokens
        mx.set_default_device(mx.gpu)
        mx.random.seed(42)
        mx.set_memory_limit(5*1024**3);mx.set_cache_limit(256*1024**2)
        self.identity=read(E/'model_identity.json')
        folder='models--'+self.identity['model_id'].replace('/','--')
        path=ROOT/'model_cache'/folder/'snapshots'/self.identity['revision']
        self.config=read(path/'config.json')
        self.model,self.processor=load(str(path))
        self.device='Apple Metal via MLX'
        self.env={'platform':platform.platform(),'python':platform.python_version(),'machine':platform.machine(),'device':self.device,'seed':42,'runtime':'mlx-vlm','quantization':self.config.get('quantization',self.config.get('quantization_config')),'versions':{p:version(p) for p in ['mlx','mlx-vlm','transformers','pillow','huggingface_hub']},'processor':self.processor.image_processor.to_dict(),'model':self.identity,'temperature':0.0,'batch_size':1,'memory_limit_bytes':5*1024**3,'cache_limit_bytes':256*1024**2,'hourly_price_usd':0.0,'price_assumption':'Existing local Mac: zero incremental cloud rental charge. Electricity, device depreciation and labor excluded; not a total economic cost estimate.'}
        self.last={}
    def sync(self):self.mx.synchronize()
    def ask(self,image,question,max_new_tokens=128,examples=None):
        msgs=[];images=[]
        for im,note in examples or []:
            images.append(im)
            msgs.extend([{'role':'user','content':[{'type':'image'},{'type':'text','text':question}]},{'role':'assistant','content':[{'type':'text','text':json.dumps(note)}]}])
        images.append(image)
        msgs.append({'role':'user','content':[{'type':'image'},{'type':'text','text':question}]})
        formatted=self.processor.apply_chat_template(msgs,add_generation_prompt=True,tokenize=False)
        inputs=self.prepare_inputs(self.processor,images=images,prompts=formatted,image_token_index=getattr(self.model.config,'image_token_index',None),add_special_tokens=self.should_add_special_tokens(self.model.config.model_type,self.processor))
        shapes={k:list(v.shape) for k,v in inputs.items() if hasattr(v,'shape')}
        length=int(inputs['input_ids'].shape[1])
        image_token=self.config.get('image_token_id',self.config.get('image_token_index'))
        visual=int(self.mx.sum(inputs['input_ids']==image_token).item()) if image_token is not None else None
        data={k:v for k,v in inputs.items() if k not in ('input_ids','pixel_values','attention_mask')}
        out=self.generate(self.model,self.processor,formatted,input_ids=inputs['input_ids'],pixel_values=inputs.get('pixel_values'),mask=inputs.get('attention_mask'),**data,max_tokens=max_new_tokens,temperature=0.0,verbose=False)
        self.sync()
        raw=out.text.strip()
        self.last={'raw':raw,'input_tokens':length,'reported_prompt_tokens':out.prompt_tokens,'image_token_count':visual,'output_tokens':out.generation_tokens,'processor_shapes':shapes,'image_grid_thw':inputs['image_grid_thw'].tolist() if 'image_grid_thw' in inputs else None,'resized_dimensions':list(image.size),'max_new_tokens':max_new_tokens,'peak_memory_gb':out.peak_memory,'cached_tokens':out.cached_tokens,'rendered_prompt':formatted}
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
