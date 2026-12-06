import json
from inspector import parse_note,inspect_v0
from course_support import inspection_metrics,freeze_record
import pytest

def test_baseline_negation_and_empty_contract():
    n=inspect_v0(None,lambda *a,**k:'No defects found.')
    assert n=={'verdict':'DEFECTIVE','defect_type':None,'description':''}

def test_good_negation_is_not_substring_classified():
    n=parse_note(json.dumps({'verdict':'GOOD','defect_type':None,'description':'No defects found.'}))
    assert n['verdict']=='GOOD' and not n['fallback']

@pytest.mark.parametrize('raw',['not JSON','{}','[]','null','{"verdict":"GOOD","defect_type":null,"description":""}','{"verdict":"DEFECTIVE","defect_type":null,"description":"damage"}','{"verdict":"GOOD","defect_type":"crack","description":"damage"}'])
def test_malformed_retained_and_flagged(raw):
    n=parse_note(raw)
    assert n['fallback'] and n['raw']==raw and n['verdict']=='DEFECTIVE'

def test_fenced_json():
    assert not parse_note('```json\n{"verdict":"DEFECTIVE","defect_type":"chip","description":"Missing rim segment."}\n```')['fallback']

def test_invalid_rows_not_dropped():
    rows=[{'truth':'good','prediction':'good'},{'truth':'good','prediction':'invalid'},{'truth':'defective','prediction':'defective'},{'truth':'defective','prediction':'invalid'}]
    m=inspection_metrics(rows)
    assert m['n']==4 and m['accuracy']==.5 and m['defect_f1']==pytest.approx(2/3)
    assert m['confusion_rows_good_defective_columns_good_defective_invalid']==[[1,0,1],[0,1,1]]

def test_frozen_record_rejects_change(tmp_path):
    p=tmp_path/'freeze.json'; freeze_record(p,{'ids':[1,2]})
    with pytest.raises(ValueError):freeze_record(p,{'ids':[2,3]})


def test_observed_string_null_normalization():
    raw='{"verdict":"GOOD","defect_type":"null","description":"Continuous rim."}'
    note=parse_note(raw)
    assert note["verdict"]=="GOOD" and note["defect_type"] is None
    assert not note["fallback"] and note["normalizations"] and note["raw"]==raw
