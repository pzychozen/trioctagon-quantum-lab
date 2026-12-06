"""Small engineering datasets and existing-operation networks with controls."""
import numpy as np
from .program_examples import blank,spec,example as program_example
from .network import NetworkGate as G
from .research_sequences import dataset
NAMES=('Order-sensitive memory','Interacting reservoir','Circular memory control')
TASKS=('Delayed recall','Temporal pattern','Delayed XOR')
def architecture(name=NAMES[0]):
    if name==NAMES[2]:return program_example('Circular memory')
    d=blank(1 if name==NAMES[0] else 2,name)
    if name not in NAMES:raise ValueError('Unknown research example.')
    d.gates=[G('Ry',(0,),angle=0),G('Rz',(0,),angle=.23)]
    if d.qubits==2:
        d.add_connection('Basic',*d.node_ids);d.gates.extend([G('Rx',(1,),angle=.11),G('Phase',(0,1),angle=.17),G('CX',(0,1))])
    d.validate();d.inputs={'signal':spec(.1,-1,1,[dict(kind='angle',operation=d.gates[0].operation_id)])}
    d.parameters_bindings={'turn':spec(.23,-1,1,[dict(kind='angle',operation=d.gates[1].operation_id)])}
    d.outputs={f'q{q}_{axis}':dict(kind='bloch',nodes=[d.node_ids[q]],axis=axis) for q in range(d.qubits) for axis in 'XYZ'}
    if d.qubits==2:
        d.outputs.update({a+b:dict(kind='correlation',nodes=d.node_ids,axis=a+b) for a in 'XYZ' for b in 'XYZ'})
    return d.validate()
def task_data(task='Delayed XOR',seed=710,partition='train',sequences=6,length=8):
    if task not in TASKS:raise ValueError('Unknown temporal task.')
    rng=np.random.default_rng(seed);rows=[]
    for s in range(sequences):
        bits=rng.integers(0,2,length)
        for i,b in enumerate(bits):
            previous=int(bits[i-1]) if i else 0
            target=(.25 if previous else -.25) if task=='Delayed recall' else float(previous==1 and b==0) if task=='Temporal pattern' else float(previous!=b)
            rows.append(dict(sequence=f'{partition}-{s}',inputs={'signal':.25 if b else -.25},targets={'target':target},score=i>0))
    return dataset(rows,task+' '+partition)
