"""Record measured Stage 2 results without changing Stage 1 metrics or history."""
import json,sys,os,statistics,hashlib
from pathlib import Path
R=Path(__file__).resolve().parent;E=R/'evidence';sys.path.insert(0,str(R.parent))
from course_support import record_metrics,stable_hash
from verify_module2 import verify

def read(n):return json.loads((E/n).read_text())
def main():
 verify();gold=read('corpus_gold_v1.json')['payload']['gold'];answers=read('answers_final.json');audit=read('claim_audit.json');judges=read('judgments_v2.json');retrieval=read('retrieval_results.json');selection=read('retrieval_selection.json')['payload']
 scored=[r for r in judges['records'] if r['group']=='gold'];assert len(scored)==len(gold)==24
 byid={r['id']:r for r in audit['records']}
 unsupported=[r for r in answers['records'] if r['group']=='unsupported'];assert len(unsupported)==5
 metrics={'n_corpus':126,'n_reviews':120,'n_gold':24,'n_multihop':4,'baseline_recall':retrieval['retrieve_v0']['table'],'final_recall':retrieval[selection['method']]['table'],'selected_retriever':selection['method'],'strict_recall4_improvement':selection['improved'],'hybrid_upgrade_decision':'REJECT: recall@4 ties baseline, recall@1 worsens; simplicity tie-break retains baseline. C2.2 Not Yet.','generator':answers['environment']['model'],'judge':judges['environment']['model'],'shared_generator_judge_weights':answers['environment']['model']==judges['environment']['model'],'judge_n':len(scored),'judge_invalid_count':sum(not r['valid'] for r in scored),'faithfulness':sum(r['faithfulness'] or 0 for r in scored)/(2*len(scored)),'answer_relevance':sum(r['relevance'] or 0 for r in scored)/(2*len(scored)),'score_definition':'Independent 0/1/2 axes, sum/(2*24); invalids zero. Not Ragas metrics or objective truth.','faithfulness_valid_only':statistics.mean(r['faithfulness']/2 for r in scored if r['valid']),'relevance_valid_only':statistics.mean(r['relevance']/2 for r in scored if r['valid']),'meaningful_refusals':sum(byid[r['id']]['meaningful_refusal'] is True for r in unsupported),'refusal_denominator':5,'refusal_phrase_matches':sum(r['phrase_match'] for r in unsupported),'gold_unnecessary_refusals':sum(r['phrase_match'] for r in answers['records'] if r['group']=='gold'),'validation_fallbacks':sum(r['validation_fallback'] for r in answers['records']),'answers_with_citation_corrections':sum(bool(r['corrections']) for r in answers['records']),'fully_answered_gold_by_assisted_audit':sum(r['answer_complete'] is True for r in audit['records'] if r['group']=='gold'),'audit_identity':audit['reviewer'],'gold_sha256':read('corpus_gold_v1.json')['sha256'],'answers_sha256':stable_hash(answers),'judgments_sha256':stable_hash(judges),'trained':False,'module_mastery':'NOT YET — C2.2 requires strict recall@4 improvement; baseline is already 1.0.'}
 disagreements=[{'id':r['id'],'judge_faithfulness':r['faithfulness'],'judge_relevance':r['relevance'],'assisted_audit_faithfulness':byid[r['id']]['faithfulness_manual_0_2'],'assisted_audit_relevance':byid[r['id']]['relevance_manual_0_2'],'audit_note':byid[r['id']]['notes']} for r in scored if not r['valid'] or r['faithfulness']!=byid[r['id']]['faithfulness_manual_0_2'] or r['relevance']!=byid[r['id']]['relevance_manual_0_2']]
 metrics['judge_assisted_audit_disagreements']=len(disagreements)
 metrics['calibration_correct_both_axes']=sum(r['valid'] and all(r[k]==r['case']['expected'][k] for k in ['faithfulness','relevance']) for r in judges['records'] if r['group']!='gold')
 metrics['calibration_n']=3
 (E/'judge_audit_comparison.json').write_text(json.dumps(disagreements,indent=2))
 (E/'stage2_summary.json').write_text(json.dumps(metrics,indent=2))
 os.chdir(R.parent);ledger=Path('capstone_metrics.json');previous=json.loads(ledger.read_text())
 if 'stage2_rag' not in previous:record_metrics('stage2_rag',**metrics)
 else:assert previous['stage2_rag']==metrics,'Preserve prior ledger entry; explicitly version changed evaluations.'
 print(json.dumps(metrics,indent=2))
if __name__=='__main__':main()
