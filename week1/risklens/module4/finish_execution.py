"""Complete measurement correction after original pipeline, without changing the gate."""
import json,time,sys,subprocess,shutil
from pathlib import Path
R=Path(__file__).resolve().parent;E=R/'evidence'
while not (E/'q4_requests.jsonl').exists() or len((E/'q4_requests.jsonl').read_text().splitlines())<50:time.sleep(10)
assert (E/'artifact_storage.json').exists()
# Candidate measurements must begin after migration. The file timestamp is local operational evidence.
for arm in ['fp16_reference','q8','q4']:
 assert (E/f'{arm}_warmup.json').stat().st_mtime>(E/'artifact_storage.json').stat().st_mtime,'Candidate overlapped storage move; preserve and rerun explicitly'
pilot=E/'storage_setup_pilot';pilot.mkdir(exist_ok=False)
for name in ['stage3_control_requests.jsonl','stage3_control_runtime.json','stage3_control_warmup.json','evaluate_stage3_control.log']:shutil.move(str(E/name),str(pilot/name))
with (E/'evaluate_stage3_control.log').open('x') as f:subprocess.run([sys.executable,str(R/'experiment.py'),'evaluate','stage3_control'],stdout=f,stderr=subprocess.STDOUT,check=True)
with (E/'score.log').open('x') as f:subprocess.run([sys.executable,str(R/'score.py')],stdout=f,stderr=subprocess.STDOUT,check=True)
print('All four arms scored with clean control benchmark; original pilot retained.',flush=True)
