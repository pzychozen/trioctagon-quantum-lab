"""Small reproducible example set and bounded engineering measurements."""
from pathlib import Path
import json,sys
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from lab.scene import SceneDocument,export_network
from lab.network import demonstration,execute_network,DEMO_NAMES
from lab.ui_network import demo_controls
folder=ROOT/'examples/network';folder.mkdir(exist_ok=True)
records=[]
for name in DEMO_NAMES:
    for control in demo_controls(name):
        doc=SceneDocument.from_network(demonstration(name,control));slug=(name+'_'+control).lower().replace(' / ','_').replace(' ','_')
        doc.save(folder/(slug+'.json'))
        session=execute_network(doc);r=session.history[-1]
        records.append(dict(name=name,control=control,modules=doc.qubits,operations=session.index,
            execution_seconds=session.elapsed,observation_seconds=session.observation_elapsed,state_bytes=r['state_bytes'],branch_weight=r['branch_probability'],destination_fidelity=r['destination_fidelity'],joint_purity=r['logical_purity'],pending_messages=r['pending_messages']))
# A runnable, multi-level architecture using the same ordinary transfer circuit.
stack=SceneDocument.from_network(demonstration('Transfer through intermediates'))
stack.name='Three-level six-module transfer';stack.positions=[[-2,0,0],[2,0,0],[-2,0,3],[2,0,3],[-2,0,6],[2,0,6]]
stack.rotations=[[0,0,0],[0,0,30],[0,30,0],[0,30,30],[30,0,0],[30,0,30]]
stack.groups=[dict(id='all',name='Architecture',parent=None,members=stack.node_ids)]+[dict(id=f'level-{k}',name=f'Level {k+1}',parent='all',members=stack.node_ids[2*k:2*k+2]) for k in range(3)]
stack.save(folder/'three_level_transfer.json');session=execute_network(stack)
assert session.history[-1]['destination_fidelity']>1-1e-11
evidence=ROOT/'evidence/network';evidence.mkdir(exist_ok=True)
export_network(evidence/'THREE_LEVEL_TRANSFER.json',session)
large=SceneDocument.from_network(demonstration('Six-module GHZ'));large.gates=[];large.name='Twelve-module architecture — layout only'
while large.qubits<12:large.duplicate_node(0)
large.positions=[[float((q%4)*3),0.,float((q//4)*3)] for q in range(12)];large.notes='Editable architecture; exceeds six-module logical execution limit. No partial execution.'
large.save(folder/'twelve_module_layout_only.json')
report=dict(scope='Single local engineering executions, not comparative performance benchmarks. Timing varies with CPU and scheduling. Joint state bytes exclude history, rendering and process overhead.',cases=records,runnable_stacked_architecture=True,editable_oversize_architecture=True)
(evidence/'EXAMPLE_EXECUTIONS.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(executed_cases=len(records),example_files=len(list(folder.glob('*.json'))),six_module_state_bytes=session.history[-1]['state_bytes'],stacked_transfer_fidelity=session.history[-1]['destination_fidelity']),indent=2))
