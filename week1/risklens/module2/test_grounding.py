import json
import pytest
from grounded_engine import validate_render,REFUSAL
HITS=[{'source':'review_x','kind':'review','text':'It lasted three months for me.'},{'source':'spec_x','kind':'doc','text':'Warranty: 24 months on motor only.'}]
def test_exact_review_quote_is_attributed_not_a_guarantee():
 answer,info=validate_render(json.dumps({'refusal':False,'claims':[{'source':'review_x','quote':'It lasted three months for me.'}]}),HITS)
 assert info['valid'] and 'One reviewer reports' in answer and '[review_x]' in answer
@pytest.mark.parametrize('claim',[{'source':'spec_x','quote':'Warranty: 24 months on everything.'},{'source':'spec_x','quote':''}])
def test_unknown_or_fabricated_quote_refuses(claim):
 answer,info=validate_render(json.dumps({'refusal':False,'claims':[claim]}),HITS)
 assert answer==REFUSAL and info['validation_fallback']
@pytest.mark.parametrize('raw',['not JSON','{"refusal":false,"claims":[]}','{"refusal":"false","claims":[]}','{"refusal":true,"claims":[{"source":"spec_x","quote":"Warranty: 24 months on motor only."}]}'])
def test_invalid_contract_does_not_leak_answer(raw):
 answer,info=validate_render(raw,HITS);assert answer==REFUSAL and info['validation_fallback']
def test_model_refusal_is_distinct_from_validation_fallback():
 answer,info=validate_render('{"refusal":true,"claims":[]}',HITS)
 assert answer==REFUSAL and info['model_refusal'] and not info['validation_fallback']


def test_bracketed_source_is_normalized_and_logged():
 raw=json.dumps({'refusal':False,'claims':[{'source':'[review_x]','quote':HITS[0]['text']}]})
 answer,info=validate_render(raw,HITS)
 assert info['valid'] and info['claims'][0]['source']=='review_x' and info['corrections']

def test_wrong_source_is_repaired_only_by_unique_exact_match():
 raw=json.dumps({'refusal':False,'claims':[{'source':'spec_x','quote':HITS[0]['text']}]})
 answer,info=validate_render(raw,HITS)
 assert info['valid'] and info['claims'][0]['source']=='review_x'
 assert info['corrections'][0]['kind']=='unique_exact_span_source_repair'

def test_ambiguous_quote_does_not_get_an_invented_source():
 raw=json.dumps({'refusal':False,'claims':[{'source':'absent','quote':HITS[0]['text']}]})
 answer,info=validate_render(raw,HITS+[{'source':'duplicate','kind':'review','text':HITS[0]['text']}])
 assert answer==REFUSAL and info['validation_fallback']
