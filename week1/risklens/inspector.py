"""RiskLens inspector; parsing errors are explicit conservative review fallbacks."""
import json, re

def parse_note(raw):
    try:
        text=raw.strip()
        if text.startswith('```'):
            text=re.sub(r'^```(?:json)?\s*','',text,flags=re.I)
            text=re.sub(r'\s*```$','',text)
        note=json.loads(text)
        if not isinstance(note,dict): raise ValueError('not an object')
        if not {'verdict','defect_type','description'} <= note.keys(): raise ValueError('missing fields')
        if note['verdict'] not in ('GOOD','DEFECTIVE'): raise ValueError('invalid verdict')
        normalizations=[]
        if note['verdict']=='GOOD' and note['defect_type']=='null':
            note['defect_type']=None
            normalizations.append('Converted literal string null to JSON null for GOOD verdict')
        if not isinstance(note['description'],str) or not note['description'].strip(): raise ValueError('empty description')
        if note['verdict']=='DEFECTIVE' and (not isinstance(note['defect_type'],str) or not note['defect_type'].strip()): raise ValueError('missing defect type')
        if note['verdict']=='GOOD' and note['defect_type'] is not None: raise ValueError('GOOD requires null defect type')
        return {k:note[k] for k in ('verdict','defect_type','description')} | {'fallback':False,'raw':raw,'normalizations':normalizations}
    except (ValueError,TypeError,AttributeError) as error:
        return {'verdict':'DEFECTIVE','defect_type':'unverified_requires_review','description':'Model response could not be validated; manual visual inspection required. No defect is confirmed.','fallback':True,'parse_error':str(error),'raw':raw}

def inspect_v0(image, ask_vlm):
    # Exact official baseline logic, with the GIVEN ask_vlm dependency injected.
    answer=ask_vlm(image,'Is this defective?',max_new_tokens=30)
    return {'verdict':'DEFECTIVE' if 'DEFECT' in answer.upper() else 'GOOD', 'defect_type':None,'description':''}
