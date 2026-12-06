"""Protect evaluation from invalid votes and accidental baseline contamination."""
from judge import parse

def test_negated_vote_is_invalid():
 assert parse('{"choice":"NOT B","reason":"negation"}','pair')['invalid']
def test_non_integer_score_is_invalid():
 assert parse('{"score":true,"reason":"not a number"}','content')['invalid']
def test_exact_tie_retained():
 assert parse('{"choice":"TIE","reason":"equal support"}','pair')['choice']=='TIE'
def test_score_bounds():
 assert parse('{"score":6,"reason":"outside scale"}','content')['invalid']
def test_missing_reason_retained_as_invalid():
 assert parse('{"choice":"A"}','pair')['invalid']
