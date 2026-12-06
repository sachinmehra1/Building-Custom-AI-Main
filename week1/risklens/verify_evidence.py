"""Validate saved evidence without performing or inventing model inference."""
import json,hashlib,statistics,math
from pathlib import Path
from course_support import stable_hash,inspection_metrics
from inspector import parse_note
ROOT=Path(__file__).resolve().parent
E=ROOT/'evidence'
def load(name):return json.loads((E/name).read_text())
def verify():
    split=load('split_v1.json');assert stable_hash(split['payload'])==split['sha256']
    groups=split['payload']['splits'];seen=set()
    for group,rows in groups.items():
        for row in rows:
            assert row['image_id'] not in seen;seen.add(row['image_id'])
            assert hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['file_sha256']
    assert all(sum(r['label']==c for r in groups['test'])>=20 for c in ['good','defective'])
    results=[]
    for path in sorted(E.rglob('*.json')):
        if not (path.name.startswith(('dev_','resolution_','test_'))):continue
        obj=json.loads(path.read_text())
        if 'records' not in obj:continue
        expected=groups['test' if path.name.startswith('test_') else 'dev']
        assert [r['image_id'] for r in obj['records']]==[r['image_id'] for r in expected]
        assert [r['truth'] for r in obj['records']]==[r['label'] for r in expected]
        assert obj['metrics']==inspection_metrics(obj['records'])
        assert all(r['seconds']>0 for r in obj['records'])
        if path.with_suffix('.jsonl').exists():
            assert [json.loads(line) for line in path.with_suffix('.jsonl').read_text().splitlines()]==obj['records']
        assert math.isclose(obj['mean_seconds_per_image'],statistics.mean(r['seconds'] for r in obj['records']))
        assert all(obj['started_utc']<=r['recorded_utc']<=obj['finished_utc'] for r in obj['records'])
        for row in obj['records']:
            if 'reported_prompt_tokens' in row:assert row['input_tokens']==row['reported_prompt_tokens']
        if path.parent==E:
            assert obj['environment']['model']==load('model_identity.json')
            for row in obj['records']:
                if 'error' in row:
                    assert row['prediction']=='invalid'
                    continue
                expected_note=({'verdict':'DEFECTIVE' if 'DEFECT' in row['raw'].upper() else 'GOOD','defect_type':None,'description':''} if obj['baseline'] else parse_note(row['raw']))
                assert row['note']==expected_note
                assert row['prediction']==expected_note['verdict'].lower()
        results.append(str(path.relative_to(E)))
    if (E/'selection_v1.json').exists():
        s=load('selection_v1.json');assert s['sha256']==stable_hash(s['payload'])
        assert s['payload']['split_sha256']==split['sha256']
        assert s['payload']['model']==load('model_identity.json')
        assert s['payload']['plan_sha256']==stable_hash(load('experiment_plan.json'))
        for p,h in s['payload']['implementation_sha256'].items(): assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
        for p in ['test_baseline.json','test_final.json']:
            if (E/p).exists():
                result=load(p)
                assert result['started_utc']>s['created_utc']
                assert result['longest_edge']==s['payload']['longest_edge']
                assert result['prompt']==('Is this defective?' if p=='test_baseline.json' else s['payload']['prompt']['text'])
    print(json.dumps({'verified_split_counts':split['payload']['counts'],'verified_result_files':results,'test_f1_improvement':(load('test_final.json')['metrics']['defect_f1']>load('test_baseline.json')['metrics']['defect_f1']) if (E/'test_final.json').exists() else None},indent=2))
if __name__=='__main__':verify()
