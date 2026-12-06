"""Long causal histories, operation failure receipts, and campaign interruption."""
from pathlib import Path
import sys,argparse,threading,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from unittest.mock import patch
from lab.program_examples import example,spec,blank
from lab.network import NetworkGate
from lab.computing.runner import run_sequence,verify_stream
from lab.computing.state import StateVector
from lab.computing.campaign import run_campaign
from lab.computing.storage import atomic_json,load_checkpoint
from lab.research_examples import architecture
from computing_jobs import csv_source

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();out=a.output;out.mkdir(parents=True,exist_ok=False);checks={}
    d=example('Repeated measurement feedback');g=NetworkGate('Ry',(0,),angle=0);d.gates.insert(0,g);d.validate();d.inputs={'signal':spec(.1,-1,1,[dict(kind='angle',operation=g.operation_id)])};d.validate();source=csv_source(out,'causal',600,917);config={'profile':'Training','budget':{'record_chunk_bytes':65536,'checkpoint_every':64}}
    r=run_sequence(d,source,out/'causal',config,out);assert r['status']=='completed' and r['resources']['maximum_causal_items']<=8;checks['600 measurement/message invocations bounded']=r['resources'];checks['causal replay']=verify_stream(out/'causal',out/'causal-replay',out)
    original=StateVector.primitive;calls=0
    def failure(self,op):
        nonlocal calls
        calls+=1
        if calls==2:raise RuntimeError('Injected device failure at primitive boundary')
        return original(self,op)
    with patch.object(StateVector,'primitive',failure):r=run_sequence(architecture(),source,out/'failed-device',config,out)
    assert r['status']=='rejected' and 'Injected device failure' in r['error'];meta,_=load_checkpoint(out/'failed-device/checkpoint');assert meta['metadata']['completed_operations']==0;checks['unexpected device failure cannot claim completion']=True
    stop=threading.Event();axes={'parameters':[{'turn':.1},{'turn':.2},{'turn':.3}]};c={**config,'workers':2}
    def progress(e):stop.set()
    r=run_campaign(architecture(),source,out/'cancel-campaign',c,out,axes=axes,objective={'output':'q0_Z','target':'target'},cancel=stop,progress=progress);assert r['status'] in ('cancelled','completed')
    r=run_campaign(architecture(),source,out/'cancel-campaign',c,out,axes=axes,objective={'output':'q0_Z','target':'target'},resume=True);assert r['status']=='completed' and r['completed']==3;checks['independent campaign resumes after cancellation']=True
    # A complete new-adapter register above the inherited Program cap.
    n=22;d=blank(n,'22-qubit budgeted GHZ');d.recording_profile='Selected';d.selected_modules=[0,n-1];d.selected_pairs=[[0,n-1]];d.gates=[NetworkGate('H',(0,))]
    for i in range(n-1):d.add_connection('Core',d.node_ids[i],d.node_ids[i+1]);d.gates.append(NetworkGate('CX',(i,i+1)))
    d.outputs={'p1':dict(kind='p1',nodes=[d.node_ids[0]]),'zz':dict(kind='correlation',nodes=[d.node_ids[0],d.node_ids[-1]],axis='ZZ')};d.validate()
    r=run_sequence(d,{'kind':'inline','rows':[{'inputs':{}}]},out/'ghz22',{'profile':'Training','budget':{'ram_bytes':1024**3,'chunk_bytes':65536}});assert r['status']=='completed';np.testing.assert_allclose([r['last_response']['outputs'][k] for k in ('p1','zz')],[.5,1],atol=2e-11);checks['complete 22-qubit budgeted GHZ']=r['resources']
    atomic_json(out/'SUMMARY.json',dict(passed=True,checks=checks));print('Boundary checks passed',len(checks))
if __name__=='__main__':main()
