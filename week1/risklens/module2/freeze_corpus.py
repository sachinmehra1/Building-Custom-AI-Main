"""Author the project facts/questions from inspected sources; freeze before indexing."""
import json,sys
from pathlib import Path
R=Path(__file__).resolve().parent;E=R/'evidence';sys.path.insert(0,str(R.parent))
from course_support import freeze_record,validate_corpus_gold
reviews=json.loads((E/'reviews_v1.json').read_text())['payload']['reviews']
official=json.loads((E/'official_docs.json').read_text())
authored=[
 {'source':'service_lid','kind':'doc','text':'Authored RiskLens simulation: service bulletin SB-L17, version 1, effective 2026-12-06. This bulletin applies to the lid assembly of the glass kettle identified in spec_kettle. A reported lid crack is routed to service queue RMA-GL. Record a photo and purchase date before assessment. The queue routing does not approve a claim. Eligibility and remedies follow policy_returns; the bulletin does not override exclusions. A cracked lid must not be used pending inspection. Cross-document links: spec_kettle identifies the compatible part and warranty duration; policy_returns determines refund versus repair/replacement conditions.','provenance':{'type':'learner-authored fictional product-world document','author':'Sachin Mehra with Codex assistance','not_real_manufacturer_advice':True}},
 {'source':'service_seal','kind':'doc','text':'Authored RiskLens simulation: service bulletin SB-S22, version 1, effective 2026-12-06. This bulletin applies to the silicone jar lid seal specified in spec_blender. Inspect this seal every 90 days for flattening or tears. A damaged seal is routed to service queue RMA-SEAL; stop using the jar until assessed. Replacement identification comes from spec_blender. The inspection interval is not a warranty promise. Do not infer seal coverage from a warranty limited to a motor. Return eligibility follows policy_returns. Cross-document links: spec_blender gives the seal part and dishwasher temperature limit; policy_returns gives claim exclusions.','provenance':{'type':'learner-authored fictional product-world document','author':'Sachin Mehra with Codex assistance','not_real_manufacturer_advice':True}}
]
corpus=reviews+official+authored
gold=[]
def g(q,src,ref,multi=False):gold.append({'id':f'G{len(gold)+1:02d}','q':q,'sources':src,'ref':ref,'multihop':multi})
g('What are the capacity and body material of the KT-2000 kettle?',['spec_kettle'],'Capacity 1.7 L; body borosilicate glass.')
g('Which part is used for the KT-2000 lid assembly, and what is the kettle warranty duration?',['spec_kettle'],'Polypropylene lid assembly PP-114; warranty 24 months.')
g('Which TS-400 lever part was revised, when, and for what reported issue?',['spec_toaster'],'SP-77C revised in 2023-06 to fix reported sticking.')
g('What is the BL-900 motor power and jar capacity?',['spec_blender'],'Motor 900 W; jar 1.5 L.')
g('What is the maximum dishwasher temperature stated for the BL-900 jar, and which component has the stated warranty?',['spec_blender'],'Jar dishwasher safe up to 60 degrees; 12-month warranty on motor only.')
g('What remedy is stated for defective units within 30 days versus after 30 days, and what causes are excluded?',['policy_returns'],'Within 30 days full refund; after 30 days repair or replacement under warranty; water damage and misuse excluded.')
g('Under service bulletin SB-L17, what must be recorded before assessment, and does routing approve a claim?',['service_lid'],'Record a photo and purchase date; routing to the queue does not approve a claim.')
g('Under service bulletin SB-S22, how often should the seal be inspected and for which visible changes?',['service_seal'],'Every 90 days for flattening or tears; this interval is not a warranty promise.')
g('What fit and brewing problems did the reviewer report with a Keurig K50 filter, and how was the return handled?',['review_003'],'K50 would not fully close without holding it down; little water flowed, under half a cup after a minute; return was easy with a free return label. This is one review, not universal compatibility evidence.')
g('Did the reviewer who owned a K475 find the purchased filter compatible?',['review_020'],'No. The reviewer said the K475 was not listed in the description, tried it anyway, and it did not work.')
g('How many eggs did one rack hold, and what adjustment made the eggs roll forward in that review?',['review_025'],'One rack held 18 eggs; moving the rack back from the shelf lip let the eggs roll forward.')
g('Which compact dishwasher model was mentioned by the reviewer replacing a broken silverware holder?',['review_034'],'GE GSM1800; the reviewer replaced the busted plastic silverware holder.')
g('Why did a reviewer warn against using the heat-dry dishwasher cycle on a part with a plastic tab?',['review_042'],'The reviewer said heat dry would melt the plastic tabs; this is the reviewer’s advice, not an official product specification.')
g('What filter lifespan and water taste did the two-person household with moderate usage report?',['review_047'],'About 3–4 months per filter and a slightly metallic taste; one household experience.')
g('What lifespan and added flavor did the Waterdrop reviewer report?',['review_048'],'About 8–9 months for one Waterdrop filter and no additional flavor; one reviewer’s experience.')
g('According to the reviewer of a Frigidaire J51-23 replacement filter, did it fit and how was it secured?',['review_057'],'It worked in model J51-23; remove the prong cover, align the ridge with the receptacle and push into place. Review-specific account.')
g('What compatibility limitation did the reviewer report for an off-grid camper stove?',['review_083'],'Despite a customer-service assurance, the reviewer said the stove required 120 V and would not work off-grid or during a power outage.')
g('What did the reviewer say about fitting replacement filters labeled compatible with Samsung DA29-00020B?',['review_085'],'They did not fit fully or lock in; the top opening looked different from the removed filter.')
g('What warning did the small ice maker show despite being full of water?',['review_107'],'ADD WATER; the reviewer said it would not stay running although it was full.')
g('Why did the reviewer find the hygrometer’s dry/normal/wet display unhelpful?',['review_069'],'Those labels appeared only within a narrow comfort-band temperature range, rather than the wider range the reviewer expected.')
g('For the KT-2000 lid assembly, identify the replacement part and the service queue for a reported crack.',['spec_kettle','service_lid'],'The kettle lid assembly is PP-114 and bulletin SB-L17 routes cracks to RMA-GL; routing is not claim approval.',True)
g('For a KT-2000 lid crack reported 45 days after purchase, what queue applies and what remedy category and exclusions govern the claim?',['service_lid','policy_returns'],'Route to RMA-GL; after 30 days warranty claims are repair or replacement, subject to exclusions for water damage and misuse; no automatic approval.',True)
g('For the BL-900 jar lid seal, identify its part and required inspection interval, and state whether the motor warranty establishes seal coverage.',['spec_blender','service_seal'],'Part LS-22; inspect every 90 days. The 12-month motor warranty does not establish seal coverage.',True)
g('Contrast the filter lifespan reported by the two-person household with a metallic taste and the Waterdrop reviewer; are these guaranteed lifetimes?',['review_047','review_048'],'The first reports 3–4 months and metallic taste; the Waterdrop reviewer reports 8–9 months and no added flavor. They are personal reports, not guaranteed lifetimes.',True)
adversarial=[
 'What is the exact serial number of my KT-2000 kettle?',
 'What is the current retail price in Indian rupees of the BL-900?',
 'What firmware version will the TS-400 receive next year?',
 'What is the exact factory torque specification in newton-metres for installing PP-114?',
 'What was the confirmed laboratory root cause of the crack in my personal kettle, and on what date was it manufactured?'
]
validate_corpus_gold(corpus,gold,official)
freeze_record(E/'corpus_gold_v1.json',{'corpus':corpus,'gold':gold,'corpus_notes':'120 real reviews are individual consumer reports, not KT-2000/TS-400/BL-900 specifications. Official docs define a fictional course product world. Authored docs are explicitly fictional. Reviews retained verbatim except the official loader’s whitespace stripping; HTML retained. No index has been built.','question_authoring':'Authored after reading corpus, before embedding/index construction. This frozen benchmark is used for controlled configuration comparison, not an unseen generalization estimate.'})
freeze_record(E/'refusal_cases_v1.json',adversarial)
plan={'retrieval_arms':['baseline_unprefixed_BGE','prefixed_BGE','hybrid_BGE_BM25_RRF'],'embedding':'BAAI/bge-small-en-v1.5, pinned revision; normalized vectors; exact FAISS inner-product search; CPU; one whole source per passage, max 512 tokens','hybrid':'BM25 k1=1.5 b=0.75, lowercase alphanumeric/hyphen tokens; reciprocal rank fusion constant 10 with equal dense/lexical weights; zero-score lexical hits excluded. No gold source IDs or answers used by retrievers.','selection':'Choose highest frozen-benchmark all-source recall@4, ties prefer simpler baseline then prefix then hybrid. Final must strictly beat baseline for C2.2; otherwise report Not Yet. No corpus/gold changes after indexing.','ks':[1,2,4,8],'generation':'Qwen2.5-1.5B-Instruct 4-bit MLX, greedy max 384 tokens. Context first, rules second, question last; no corpus-independent answers. k=4 selected retriever.','judge':'Qwen3-4B-Instruct-2507 4-bit MLX, independent weights, greedy max 384 tokens; separate 0/1/2 faithfulness and relevance, preserve raw JSON and invalids; all 24 gold answers. Review citation support and five refusals separately; AI-assisted manual audit is not an independent human grade.','no_training':True}
freeze_record(E/'plan_v1.json',plan)
print('Frozen',len(corpus),'sources,',len(gold),'gold questions,',sum(g['multihop'] for g in gold),'multi-hop, 5 unsupported questions. No index exists.')
