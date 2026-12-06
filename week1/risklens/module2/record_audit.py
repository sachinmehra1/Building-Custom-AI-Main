"""Record the Codex-assisted inspection of actual final answer/hit pairs."""
import json,sys,hashlib
from pathlib import Path
from datetime import datetime,timezone
R=Path(__file__).resolve().parent;E=R/'evidence';sys.path.insert(0,str(R.parent))
from course_support import freeze_record

def read(n):return json.loads((E/n).read_text())
new=read('answers_v3.json');old=read('answers_validated_v2.json')
new_fallback=sum(r['validation_fallback'] for r in new['records'] if r['group']=='gold')
old_fallback=sum(r['validation_fallback'] for r in old['records'] if r['group']=='gold')
unsupported=[r for r in new['records'] if r['group']=='unsupported']
assert all(r['model_refusal'] is True and not r['validation_fallback'] and r['answer']=="I don't have enough information in the supplied sources to answer that question." for r in unsupported)
assert new_fallback<old_fallback
freeze_record(E/'generation_selection.json',{'selected_file':'answers_v3.json','selected_api_module':'answering_v3','generator':new['environment']['model'],'old_gold_validation_fallbacks':old_fallback,'new_gold_validation_fallbacks':new_fallback,'meaningful_refusals_after_assisted_review':5,'reason':'Fewer gold validation fallbacks and five meaningful refusals satisfy the predeclared model-adoption rule. Gold unnecessary model refusals and incomplete answers remain disclosed.','selected_results_sha256':hashlib.sha256((E/'answers_v3.json').read_bytes()).hexdigest(),'judging_uses_same_weights':True})
assert not (E/'answers_final.json').exists()
(E/'answers_final.json').write_bytes((E/'answers_v3.json').read_bytes())
notes={
'G01':'Quotes exact capacity and body material from spec_kettle.',
'G02':'Both PP-114 lid assembly and 24-month warranty are supported by spec_kettle.',
'G03':'Includes SP-77C, 2023-06 and sticking; all requested parts.',
'G04':'Includes 900 W and 1.5 L; extra seal detail is supported.',
'G05':'Preserves 60-degree jar condition and motor-only 12-month warranty.',
'G06':'Preserves within/after 30-day distinction and both exclusions.',
'G07':'Photo/purchase date and no automatic approval are both quoted.',
'G08':'90 days, flattening and tears are present.',
'G09':'Review attribution retained; quote covers fit gap, low flow, return and free label. Verbose but answers the question.',
'G10':'Quotes K475 and the explicit failed fit; does not transfer K50 evidence to K475.',
'G11':'18 eggs and moving rack away from shelf lip both supported.',
'G12':'Quotes the GE GSM1800 silverware-holder account.',
'G13':'Plastic-tab melting and heat-dry warning retained as reviewer advice, not official guidance.',
'G14':'Unnecessary refusal: retrieved review_047 supplies 3–4 months and metallic taste, but model quotation did not validate. Provenance guard prevents unsupported text at a cost to usefulness.',
'G15':'PARTIAL: quotes 8–9 months but omits the requested no-additional-flavor observation. Valid quotation does not ensure question completeness.',
'G16':'Unnecessary refusal despite retrieved J51-23 installation account; exact-span validation rejected the generated wording.',
'G17':'Unnecessary refusal despite retrieved off-grid/120 V account; exact-span validation rejected the generated wording.',
'G18':'Quotes claimed Samsung compatibility and failure to fit/lock; keeps it as one review.',
'G19':'PARTIAL: quote explains that the machine thinks it is out of water, but omits the exact ADD WATER warning and full-water condition requested in context.',
'G20':'Quotes the narrow comfort band and why it was unhelpful.',
'G21':'Correct linked trace: service_lid supports RMA-GL; spec_kettle supports PP-114. No unrelated blender queue is substituted.',
'G22':'Includes lid queue, no claim approval, post-30-day repair/replacement and exclusions. The stated 45 days falls in the quoted post-30-day category.',
'G23':'Includes LS-22, 90 days and explicit warning not to infer seal coverage from motor warranty. Extra queue sentence is supported.',
'G24':'Unnecessary model refusal despite both review_047 and review_048 being retrieved; source coverage alone did not lead to a useful comparison.'}
refused={'G14','G16','G17','G24'};partial={'G15','G19'};records=[]
for row in new['records']:
 ident=row['id'];is_u=row['group']=='unsupported';is_ref=row['phrase_match']
 for claim in row['claims']:
  hit=next(h for h in row['hits'] if h['source']==claim['source']);assert claim['quote'] in hit['text']
 records.append({'id':ident,'group':row['group'],'claim_support':'no_factual_claims' if is_ref else 'supported','citation_support':'not_applicable_refusal' if is_ref else 'all quoted spans match actual cited retrieved sources','answer_complete':None if is_u else ident not in refused|partial,'meaningful_refusal':True if is_u else False if is_ref else None,'faithfulness_manual_0_2':2,'relevance_manual_0_2':2 if is_u or ident not in refused|partial else 1 if ident in partial else 0,'notes':'Meaningful refusal: explicitly withholds the absent requested fact, contains the required phrase and adds no fabricated continuation.' if is_u else notes[ident]})
audit={'recorded_utc':datetime.now(timezone.utc).isoformat(),'reviewer':'Codex-assisted claim-by-claim source inspection; not an independent human grade.','basis':'All 29 actual v3 answers and hit texts inspected; 24 gold reference answers used for scope, not as evidence. Source-span checks corroborate citations.','records':records}
with (E/'claim_audit.json').open('x') as out:json.dump(audit,out,indent=2)
print('Selected v3; audited 29 rows, 5/5 meaningful refusals, 4 unnecessary gold refusals, 2 partial gold answers.')
