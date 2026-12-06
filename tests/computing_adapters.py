"""Executed native CPU/GPU/file comparisons, with no equation-copy reference."""
from pathlib import Path
import sys,argparse,json,tempfile
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from quantum_network import Architecture
from lab.network import PURE,demonstration
from lab.program import ProgramDocument
from lab.program_examples import example
from lab.research_examples import architecture
from lab.computing.session import ScalableSession
from lab.computing.storage import DiskBudget,save_checkpoint,load_checkpoint
from lab.computing.resources import Budget,gpu_devices

def main():
    p=argparse.ArgumentParser();p.add_argument('--gpu',action='store_true');p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    devices=['CPU','Disk']+(['GPU'] if a.gpu else []);rows=[];max_error=0
    docs=[architecture('Interacting reservoir'),example('Repeated measurement feedback')]+[ProgramDocument.from_network(demonstration(name)) for name in ('Transfer through intermediates','Teleportation','Entanglement swapping','Sequential teleportation','Localized phase disturbance','Six-module GHZ')]
    from lab.connection_examples import example as connection_example
    docs.extend(ProgramDocument.from_network(connection_example(name)) for name in ('Opposite cyclic directions','Bottom cyclic direction'))
    for bits in ('00','01','10','11'):
        d=ProgramDocument.from_network(demonstration('Teleportation'));keys=[g.key for g in d.gates if g.kind=='Measure'];d.forced_outcomes=dict(zip(keys,bits));d.name+=' forced '+bits;docs.append(d)
    for di,doc in enumerate(docs):
        for device in devices:
            events=[];s=ScalableSession(doc,dict(device=device,profile='Streaming',budget={'chunk_bytes':4096,'record_chunk_bytes':65536}),sink=events.append,state_path=a.output/f'state-{di}-{device}.bin')
            ref=Architecture(doc).session(backend=PURE);count=0
            for call in range(1 if doc.forced_outcomes else 2):
                inputs={'signal':.1*(call+1)} if 'signal' in doc.inputs else None;s.queue(inputs);ref.queue(inputs)
                while s.position<len(s.current['gates']):
                    s.step();ref.step();error=float(np.max(abs(s.state.read(0,s.state.size)-ref.psi)));assert error<2e-11,(doc.name,device,error,s.index);max_error=max(max_error,error);count+=1
                    for q in (0,doc.qubits-1):
                        from lab.scalable import reduced
                        np.testing.assert_allclose(s.state.reduced((q,)),reduced(ref.psi,doc.qubits,(q,)),atol=2e-11)
                assert s.rng.bit_generator.state==ref.rng.bit_generator.state
                np.testing.assert_allclose(list(s.read().values()),[float(v) if v is not None else v for v in ref.read()['outputs'].values()],atol=2e-11)
            rows.append(dict(name=doc.name,device=device,operations=count,error=error));s.close()
    # Pending communication and RNG survive a data-only live checkpoint.
    d=example('Repeated measurement feedback');config=dict(device='CPU',profile='Training');s=ScalableSession(d,config);s.queue()
    for _ in range(3):s.step()
    disk=DiskBudget(a.output,Budget());save_checkpoint(a.output/'checkpoint',s.state,{'session':s.checkpoint()},disk);meta,vector=load_checkpoint(a.output/'checkpoint');t=ScalableSession(d,config);t.restore(meta['metadata']['session'],vector)
    assert t.pending==s.pending
    s.step();t.step();np.testing.assert_array_equal(s.state.read(0,4),t.state.read(0,4));assert s.checkpoint()==t.checkpoint() or s.read()==t.read();s.close();t.close()
    d=ProgramDocument.from_network(connection_example('Opposite cyclic directions'));s=ScalableSession(d);s.queue();s.step();s.step();save_checkpoint(a.output/'routing-checkpoint',s.state,{'session':s.checkpoint()},disk);meta,vector=load_checkpoint(a.output/'routing-checkpoint');t=ScalableSession(d);t.restore(meta['metadata']['session'],vector)
    while s.position<len(s.current['gates']):s.step();t.step()
    assert s.routing.snapshot()==t.routing.snapshot();np.testing.assert_array_equal(s.state.a,t.state.a);s.close();t.close()
    result=dict(passed=True,cases=rows,maximum_state_entry_error=max_error,checkpoint_pending_message=True,checkpoint_routing=True,forced_teleportation_branches=4,gpu=gpu_devices() if a.gpu else 'not requested');(a.output/'SUMMARY.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
