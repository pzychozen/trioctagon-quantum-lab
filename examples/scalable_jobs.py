"""Generate portable synthetic jobs; no downloads."""
from pathlib import Path
import sys,argparse,csv
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from lab.research_examples import architecture
from lab.computing.storage import atomic_json

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);sources={}
    for name,count,seed in [('training',600,710),('validation',160,711),('held_out',160,712),('new_inputs',48,713)]:
        rng=np.random.default_rng(seed);previous=0
        with (a.output/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
            w=csv.writer(f);w.writerow(['sequence','signal','target','score'])
            for i in range(count):
                b=int(rng.integers(0,2));w.writerow([name,.25 if b else -.25,int(b!=previous),int(i>0)]);previous=b
        sources[name]=dict(kind='csv',path=name+'.csv',input_columns={'signal':'signal'},target_columns={'target':'target'},sequence_column='sequence',score_column='score')
    base=dict(schema='trioctagon-computing-job',version=1,architecture=architecture('Interacting reservoir').external(),configuration=dict(device='CPU',profile='Training',mode='Persistent',budget=dict(checkpoint_every=128,progress_every=32)))
    atomic_json(a.output/'sequence.json',{**base,'action':'sequence','source':sources['training']})
    atomic_json(a.output/'training.json',{**base,'action':'train','sources':{k:sources[k] for k in ('training','validation','held_out')},'ridge':.001,'reset_control':True})
    search={**base,'action':'campaign','source':sources['validation'],'axes':{'parameters':[{'turn':float(v)} for v in np.linspace(-.6,.6,20)]},'objective':{'output':'q0_Z','target':'target'}};search['configuration']={**base['configuration'],'workers':2};atomic_json(a.output/'search.json',search)
    independent={**base,'action':'campaign','jobs':[{'name':k,'source':sources[k]} for k in ('training','validation','held_out')]};independent['configuration']={**base['configuration'],'workers':2};atomic_json(a.output/'independent.json',independent)
    atomic_json(a.output/'inference-source.json',sources['new_inputs']);print(a.output)
if __name__=='__main__':main()
