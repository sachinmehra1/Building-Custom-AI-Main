import json,sys
from pathlib import Path
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R.parent.parent))
from course_support import freeze_record
answers=[json.loads(s) for s in (R/'answers.jsonl').read_text().splitlines()];judges=[json.loads(s) for s in (R/'judgments.jsonl').read_text().splitlines()]
assert len(answers)==29 and len(judges)==24
refusals=[r for r in answers if r['group']=='unsupported'];gold=[r for r in answers if r['group']=='gold']
for r in answers:
 by={h['source']:h for h in r['hits']}
 for c in r.get('claims',[]):assert c['source'] in by and c['quote'] in by[c['source']]['text']
meaningful=sum(r['phrase_match'] and not r.get('claims') and (r.get('model_refusal') or r.get('validation_fallback')) for r in refusals)
summary={'retrieval':{a:d['table'] for a,d in json.loads((R/'retrieval_results.json').read_text())['payload'].items()},'selection':json.loads((R/'selection.json').read_text())['payload'],'n_gold':24,'refusals':{'meaningful':meaningful,'denominator':5,'records':refusals},'generation':{'faithfulness':sum(r['verdict'].get('faithfulness',0) for r in judges if r['valid'])/48,'relevance':sum(r['verdict'].get('relevance',0) for r in judges if r['valid'])/48,'invalid_judgments':sum(not r['valid'] for r in judges),'gold_refusals':sum(r.get('model_refusal') or r.get('validation_fallback') for r in gold),'limitations':'Shared generator/judge weights; exact quotes establish span provenance but not completeness; assisted semantic audit required.'},'version_note':'New controlled authored service-link benchmark, not a retroactive improvement on original v1. Original v1 retained.'}
freeze_record(R/'stage2_revision_summary.json',summary)
print(json.dumps(summary,indent=2))
