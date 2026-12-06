"""Editable finite circuit templates; no state cloning or hidden routing."""
import copy,math
from .network import NetworkGate as G,demonstration
from .program import ProgramDocument
from .program_examples import blank,spec
from .gate_catalog import adjoint

NAMES=('QFT','Inverse QFT','Bell','GHZ','Teleportation','Sequential teleportation',
       'Entanglement swapping','Phase estimation','Grover','Increment (2-bit)',
       'Reversible half adder','Reversible Boolean AND')

def qft(targets,inverse=False):
    q=list(targets);out=[]
    for i,a in enumerate(q):
        out.append(G('H',(a,)))
        for j in range(i+1,len(q)):out.append(G('CP',(q[j],a),angle=1/2**(j-i)))
    out += [G('SWAP',(q[i],q[-i-1])) for i in range(len(q)//2)]
    return [adjoint(g) for g in reversed(out)] if inverse else out

def gates(name,targets,parameter=.25,prefix='c'):
    q=tuple(targets);n=len(q)
    if len(set(q))!=n:raise ValueError('Component targets must be distinct.')
    if name in ('QFT','Inverse QFT'):
        if not 1<=n<=6:raise ValueError('QFT templates support one to six ordered qubits.')
        return qft(q,name=='Inverse QFT')
    if name=='Bell':
        if n!=2:raise ValueError('Bell needs two targets.')
        return [G('H',(q[0],)),G('CX',q)]
    if name=='GHZ':
        if not 2<=n<=20:raise ValueError('GHZ supports two to twenty targets within execution limits.')
        return [G('H',(q[0],))]+[G('CX',(a,b)) for a,b in zip(q,q[1:])]
    if name=='Phase estimation':
        if not 2<=n<=5 or not math.isfinite(parameter) or not -1<=parameter<=1:raise ValueError('Use one to four counting qubits plus one target; phase in [-1,1] turns.')
        count=n-1;t=q[-1];out=[G('X',(t,))]
        for j,c in enumerate(q[:-1]):out += [G('H',(c,)),G('CP',(c,t),angle=2*parameter*2**(count-1-j))]
        return out+qft(q[:-1],True)
    if name=='Grover':
        if n not in (2,3):raise ValueError('Grover templates use two or three qubits; marked state is all ones.')
        phase=G('CZ' if n==2 else 'CCZ',q);h=[G('H',(x,)) for x in q];x=[G('X',(a,)) for a in q]
        rounds=1 if n==2 else 2
        return [copy.deepcopy(g) for g in h+sum(([phase]+h+x+[phase]+x+h for _ in range(rounds)),[])]
    if name=='Increment (2-bit)':
        if n!=2:raise ValueError('Increment needs MSB, LSB.')
        return [G('CX',(q[1],q[0])),G('X',(q[1],))]
    if name in ('Reversible half adder','Reversible Boolean AND'):
        if n!=3:raise ValueError('Use input a, input b, and initially-zero carry/target.')
        return [G('CCX',q)]+([G('CX',(q[0],q[1]))] if name=='Reversible half adder' else [])
    if name in ('Teleportation','Sequential teleportation','Entanglement swapping'):
        base=demonstration(name)
        if n!=base.qubits:raise ValueError(f'{name} needs {base.qubits} ordered targets.')
        out=copy.deepcopy(base.gates)
        for g in out:
            g.targets=tuple(q[i] for i in g.targets)
            if g.kind in ('Measure','Send','Await'):g.key=prefix+g.key
            if g.condition_key:g.condition_key=prefix+g.condition_key
        return out
    raise ValueError('Unknown circuit component: '+name)

def example(name,size=None,parameter=.25):
    if name in ('Teleportation','Sequential teleportation','Entanglement swapping'):
        return ProgramDocument.from_network(demonstration(name))
    default={'QFT':3,'Inverse QFT':3,'Bell':2,'GHZ':3,'Phase estimation':3,'Grover':2,'Increment (2-bit)':2,'Reversible half adder':3,'Reversible Boolean AND':3}
    n=default[name] if size is None else size;d=blank(n,name);d.gates=gates(name,range(n),parameter)
    # Examples declare all required pairs; insertion into an existing network does not add links.
    edges=set()
    for gate in d.gates:
        for op in gate.compile(n):
            if op.kind=='entangle':edges.add(tuple(sorted(op.targets)))
    for a,b in sorted(edges):d.add_connection('Basic',d.node_ids[a],d.node_ids[b])
    d.max_operations=512 if n>6 else 160;d.recording_profile='Selected' if n>6 else 'Full'
    d.selected_modules=list(range(min(n,8)));d.selected_pairs=[[0,1]] if n>1 else []
    d.outputs={'first_z':dict(kind='bloch',nodes=[d.node_ids[0]],axis='Z')}
    return d.validate()

def insert(document,name,targets,index=None,parameter=.25):
    d=ProgramDocument.from_network(document);index=len(d.gates) if index is None else index
    if type(index)is not int or not 0<=index<=len(d.gates):raise ValueError('Insertion index outside schedule.')
    added=gates(name,targets,parameter,prefix=f'c{d.next_operation_id}_')
    d.gates[index:index]=added
    return d.validate()

def duplicate_or_reverse(document,indices,reverse=False):
    d=ProgramDocument.from_network(document);indices=sorted(set(indices))
    if not indices or any(type(i)is not int or not 0<=i<len(d.gates) for i in indices):raise ValueError('Select valid circuit rows.')
    from .gate_catalog import UNITARY
    if any(d.gates[i].kind not in UNITARY or d.gates[i].condition_key for i in indices):raise ValueError('Sequence tools require unconditional supported unitary operations.')
    if reverse:
        replacement=[adjoint(d.gates[i]) for i in reversed(indices)]
        for i,g in zip(indices,replacement):g.operation_id=d.gates[i].operation_id;d.gates[i]=g
        if any(t.get('operation') in {d.gates[i].operation_id for i in indices} for table in (d.inputs,d.parameters_bindings) for spec_ in table.values() for t in spec_['targets']):raise ValueError('Remove angle bindings before reversing their sequence.')
    else:
        added=[copy.deepcopy(d.gates[i]) for i in indices]
        old_ids=[g.operation_id for g in added]
        for g in added:g.operation_id=''
        d.gates[indices[-1]+1:indices[-1]+1]=added
        d.assign_operation_ids();mapping=dict(zip(old_ids,[g.operation_id for g in added]))
        for table in (d.inputs,d.parameters_bindings):
            for definition in table.values():
                extra=[]
                for target in definition['targets']:
                    if target.get('operation') in mapping:extra.append({**target,'operation':mapping[target['operation']]})
                definition['targets']+=extra
    return d.validate()
