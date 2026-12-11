"""Demonstrate the selected delivery API on a non-test validation row; not a new score."""
import json
from pathlib import Path
from api import load_selected
R=Path(__file__).resolve().parent

def main():
 from mlx_lm import generate
 from mlx_lm.sample_utils import make_sampler
 model,tok,arm=load_selected();row=json.loads((R.parent/'module3/evidence/data_v1.json').read_text())['payload']['validation'][0]
 prompt=tok.apply_chat_template([{'role':'user','content':row['input']}],tokenize=False,add_generation_prompt=True)
 output=generate(model,tok,prompt,max_tokens=384,sampler=make_sampler(temp=0),verbose=False)
 p=R/'evidence/delivery_load_demo.json';assert not p.exists()
 p.write_text(json.dumps({'selected_arm':arm,'validation_row_id':row['id'],'output':output,'purpose':'Fresh delivery API load with hash verification; validation row excluded from test score and benchmark'},indent=2))
 print(arm,row['id'],output)
if __name__=='__main__':main()
