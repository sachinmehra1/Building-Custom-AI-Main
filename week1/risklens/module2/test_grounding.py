import json
import pytest
from answering_v2 import validate_render,REFUSAL
HITS=[{'source':'review_x','kind':'review','text':'It lasted three months for me.'},{'source':'spec_x','kind':'doc','text':'Warranty: 24 months on motor only.'}]
def test_exact_review_quote_is_attributed_not_a_guarantee():
 answer,info=validate_render(json.dumps({'refusal':False,'claims':[{'source':'review_x','quote':'It lasted three months for me.'}]}),HITS)
 assert info['valid'] and 'One reviewer reports' in answer and '[review_x]' in answer
@pytest.mark.parametrize('claim',[{'source':'absent','quote':'It lasted three months for me.'},{'source':'spec_x','quote':'Warranty: 24 months on everything.'},{'source':'spec_x','quote':''}])
def test_unknown_or_fabricated_quote_refuses(claim):
 answer,info=validate_render(json.dumps({'refusal':False,'claims':[claim]}),HITS)
 assert answer==REFUSAL and info['validation_fallback']
@pytest.mark.parametrize('raw',['not JSON','{"refusal":false,"claims":[]}','{"refusal":"false","claims":[]}','{"refusal":true,"claims":[{"source":"spec_x","quote":"Warranty: 24 months on motor only."}]}'])
def test_invalid_contract_does_not_leak_answer(raw):
 answer,info=validate_render(raw,HITS);assert answer==REFUSAL and info['validation_fallback']
def test_model_refusal_is_distinct_from_validation_fallback():
 answer,info=validate_render('{"refusal":true,"claims":[]}',HITS)
 assert answer==REFUSAL and info['model_refusal'] and not info['validation_fallback']
