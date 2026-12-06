"""Sequential real execution after teacher generation; stops on any failed gate."""
import sys,time,json,subprocess,os
from pathlib import Path
R=Path(__file__).resolve().parent;project=R.parents[2];python=sys.executable
log=R/'evidence/pipeline.log'
def run(args,output,cwd=None):
 print('START',args,flush=True)
 with output.open('a') as f:
  p=subprocess.run(args,cwd=cwd,stdout=f,stderr=subprocess.STDOUT)
 print('EXIT',p.returncode,args,flush=True)
 if p.returncode:raise SystemExit(p.returncode)
# Wait only for the already-running, authorized real teacher. Never count partial results as complete.
while True:
 raw=R/'evidence/teacher_raw_v2.jsonl'
 n=len(raw.read_text().splitlines()) if raw.exists() else 0
 if n==180:break
 if n>180:raise RuntimeError('unexpected duplicate teacher rows')
 time.sleep(10)
run([python,str(R/'curate.py')],R/'evidence/curation_run.log')
run([python,str(R/'train.py'),'prepare'],R/'evidence/training_preparation.log')
run(['git','add','week1/risklens/module3','week1/risklens/module2/revision2'],R/'evidence/pretraining_publication.log',project)
run(['git','commit','-m','Freeze Module 3 cleaned data, test membership and both training plans before training'],R/'evidence/pretraining_publication.log',project)
run(['git','push','origin','main'],R/'evidence/pretraining_publication.log',project)
for arm in ['run_a','run_b']:
 run([python,str(R/'train.py'),arm],R/f'evidence/{arm}_training.log')
for arm in ['base','run_a','run_b']:
 run([python,str(R/'runtime.py'),arm],R/f'evidence/{arm}_generation.log')
run([python,str(R/'judge.py')],R/'evidence/judge_run.log')
run([python,str(R/'summarize.py')],R/'evidence/summary_run.log')
m2=R.parent/'module2/revision2'
run([python,str(m2/'generate.py')],m2/'generation_run.log')
run([python,str(m2/'judge_answers.py')],m2/'judge_run.log')
print('EXECUTION COMPLETE; review outputs and publish notebook/milestones next.',flush=True)
