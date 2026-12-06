"""Actual optional backends, QASM interchange and native bridge verification."""
from pathlib import Path
import sys,json,tempfile,copy,time
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P));sys.path.insert(0,str(P/'tests'))
import numpy as np
from numpy.testing import assert_allclose as eq
from qiskit.quantum_info import Statevector,Operator
from qiskit import qasm3,transpile
from qiskit_aer import AerSimulator
from test_qk32_math import reference,compiled
from lab.gate_catalog import NEW,arity,describe
from lab.network import NetworkGate as G,NetworkSession,GEOMETRIC
from lab.program_examples import blank,spec
from lab.program import ProgramDocument
from lab.circuit_library import example
from lab.computing.session import ScalableSession
from lab.computing.interop import circuit,export_qasm,import_qasm
from lab.computing.mps import AerMPS
from quantum_gates import apply_mps
from lab.engine import Document,Session,Gate
from observatory.examples import hybrid_example,NAMES
from observatory.hybrid import HybridSession
OUT=P/'results'/'qk32-adapters';OUT.mkdir(parents=True,exist_ok=True)
rows=[];maximum=0.;started=time.perf_counter()
def same(a,b,label):
    global maximum
    a=np.asarray(a);b=np.asarray(b);phase=np.vdot(b,a)/np.vdot(b,b)
    error=float(np.max(abs(a-phase*b)));maximum=max(maximum,error);assert abs(abs(phase)-1)<1e-10,(label,phase);eq(a,phase*b,atol=2e-11,err_msg=label)

for kind in NEW:
    if kind in ('Reset','Custom'):continue
    n=arity(kind);d=blank(n,kind);d.initial_states={node:dict(theta_pi=.17+.13*q,phi_pi=.24-.19*q) for q,node in enumerate(d.node_ids)}
    for a in range(n):
        for b in range(a+1,n):d.add_connection('Basic',d.node_ids[a],d.node_ids[b])
    g=G(kind,tuple(reversed(range(n))),.37,phi=.21 if kind=='U' else 0.,lam=-.13 if kind=='U' else 0.);d.gates=[g];d.validate()
    base=ScalableSession(d);initial=base.state.a.copy();base.close()
    from lab.engine import rt
    expected=rt.apply(initial[:,None],reference(kind),g.targets,n,2)[:,0]
    for device in ('CPU','GPU','Disk'):
        with tempfile.TemporaryDirectory() as tmp:
            events=[];s=ScalableSession(d,dict(device=device),sink=events.append,state_path=Path(tmp)/'state.bin');s.queue();s.step();actual=s.state.read(0,1<<n);same(actual,expected,kind+' '+device)
            primitives=[e for r in events if r['kind']=='operation' for e in r['events'] if e['kind']=='primitive'];assert len(primitives)==describe(g,n)['primitive_count'];assert abs(s.model_time-describe(g,n)['model_duration'])<1e-12;s.close()
    q,receipt=circuit(d,logical_only=True);same(Statevector.from_instruction(q).data,expected,kind+' qiskit')
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'c.qasm';export_qasm(d,p,logical_only=True);imported=qasm3.loads(p.read_text());same(Statevector.from_instruction(imported).data,expected,kind+' actual QASM')
    m=AerMPS(d);apply_mps(m,d,g)
    for target in range(n):
        from lab.scalable import reduced
        eq(m.reduced((target,)),reduced(expected,n,(target,)),atol=3e-11)
    m.close()
    geo=NetworkSession(d,GEOMETRIC);geo.step();eq(geo.history[-1]['logical'],np.outer(expected,expected.conj()),atol=2e-11)
    rows.append(dict(gate=kind,backends=['CPU','GPU','Disk','Aer MPS','Qiskit','QASM3','QK20 geometry'],**{k:v for k,v in describe(g,n).items() if k in ('primitive_count','interactions','model_duration','control_action')}))

# Entangled reset, complete sampled channel in independent Aer and each state adapter.
d=example('Bell');d.gates +=[G('Reset',(0,),key='r')];d.validate()
for device in ('CPU','GPU','Disk'):
 for outcome in ('0','1'):
    x=copy.deepcopy(d);x.forced_outcomes={'r':outcome}
    with tempfile.TemporaryDirectory() as tmp:
        s=ScalableSession(x,dict(device=device),state_path=Path(tmp)/'state.bin');s.queue()
        while s.position<len(s.current['gates']):s.step()
        v=s.state.read(0,4);wanted=np.zeros(4);wanted[int(outcome)]=1;same(v,wanted,'reset '+device);assert abs(s.branch_probability-.5)<1e-12;s.close()
qc,_=circuit(d,logical_only=True);qc.save_density_matrix();aer=AerSimulator(method='density_matrix');res=aer.run(transpile(qc,aer),shots=8192,seed_simulator=3202).result();rho=np.asarray(res.data(0)['density_matrix']);eq(rho,np.diag([.5,.5,0,0]),atol=.025)
m=AerMPS(example('Bell'));routing=None
for i,g in enumerate(d.gates):routing,record=apply_mps(m,d,g,routing,i+1)
eq(m.reduced((0,)),[[1,0],[0,0]],atol=1e-12);m.close()

# Import is a bounded logical projection; never creates undeclared network links.
source='OPENQASM 3.0; include "stdgates.inc"; qubit[3] q; h q[2]; cp(0.37) q[2],q[1]; ccx q[2],q[1],q[0];'
d=import_qasm(source);assert not d.connections
for a,b in ((0,1),(0,2),(1,2)):d.add_connection('Basic',d.node_ids[a],d.node_ids[b])
s=ScalableSession(d);s.queue()
while s.position<len(s.current['gates']):s.step()
same(s.state.a,Statevector.from_instruction(qasm3.loads(source)).data,'bounded QASM import');s.close()
for bad in ('OPENQASM 3; qubit[99999999] q;','OPENQASM 3; include "private.inc"; qubit[2] q;','OPENQASM 3; qubit[2] q; for int i in [0:100000000] { x q[0]; }'):
    try:import_qasm(bad)
    except ValueError:pass
    else:raise AssertionError('unsafe/unbounded QASM accepted')

# Numerical custom export is an explicit logical synthesis, not native availability.
rng=np.random.default_rng(3203);u,_=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)))
d=example('Bell');d.gates+=[G('Custom',(1,0),matrix=np.stack((u.real,u.imag),axis=-1).tolist())];d.validate();s=ScalableSession(d);s.queue()
while s.position<len(s.current['gates']):s.step()
with tempfile.TemporaryDirectory() as tmp:
    p=Path(tmp)/'custom.qasm';export_qasm(d,p,logical_only=True);same(Statevector.from_instruction(qasm3.loads(p.read_text())).data,s.state.a,'custom actual QASM')
s.close()
for device in ('GPU','Disk'):
 with tempfile.TemporaryDirectory() as tmp:
    d.gates=[d.gates[-1]];s=ScalableSession(d,dict(device=device),state_path=Path(tmp)/'state.bin');s.queue();before=s.state.read(0,4).copy()
    try:s.step()
    except ValueError as e:assert 'CPU only' in str(e)
    else:raise AssertionError('Custom silently accepted on '+device)
    eq(before,s.state.read(0,4),atol=0);s.close()
m=AerMPS(d)
try:apply_mps(m,d,d.gates[0])
except ValueError:pass
else:raise AssertionError('Custom silently accepted on MPS')
m.close()

# Noise acts throughout the unchanged protected controls; no new protection model.
for kind in ('P','U','CRx','CP','SWAP'):
    n=1 if kind in ('P','U') else 2;d=Document(qubits=n,initial='+'*n,noise='Symmetric',strength=.23,auxiliary='Random pure',gates=[Gate(kind,tuple(range(n)),.31,phi=.12 if kind=='U' else 0.,lam=-.17 if kind=='U' else 0.)])
    s=Session(d,'TriOctagon');snap=s.step();assert snap['fidelity']>1-2e-10,(kind,snap['fidelity'])

# Native chirality chooses complete different components, with explicit manual controls.
hybrid=[]
for sign,choice in [('positive','positive'),('negative','negative'),('zero','zero')]:
    h=HybridSession(hybrid_example(NAMES[5],sign=sign));h.run();assert h.selected==choice
    v=h.quantum.state.a;expected=np.zeros(8,complex)
    if choice=='positive':expected[[0,7]]=1/np.sqrt(2)
    elif choice=='negative':expected[[0,6]]=1/np.sqrt(2)
    else:expected[0]=1
    same(v,expected,'native '+choice);hybrid.append(dict(sign=sign,selected=h.selected,events=h.events));h.close()
h=HybridSession(hybrid_example(NAMES[5],sign='negative',manual='positive'));h.run();assert h.selected=='positive';h.close()
# Expanded angle binding plus existing recorded-measurement feedback.
doc=hybrid_example(NAMES[2])
for name,raw in doc['hybrid']['programs'].items():
    p=ProgramDocument.from_external(raw);p.gates[0].kind='U';p.gates[0].phi=.14;p.gates[0].lam=-.21;doc['hybrid']['programs'][name]=p.validate().external()
h=HybridSession(doc);h.run();assert h.epoch==16 and any(e['kind']=='measurement_native' for e in h.events);h.close()
from observatory.storage import plain
result=dict(passed=True,gates=rows,max_phase_aligned_error=maximum,seconds=time.perf_counter()-started,reset_devices=['CPU','GPU','Disk','Aer MPS','Aer density'],reset_shots=8192,hybrid=hybrid,noise='Five expanded gates under original symmetric noise',scope='Bounded engineering verification; no new research campaign')
(OUT/'RESULTS.json').write_text(json.dumps(plain(result),indent=2)+'\n',encoding='utf-8');print(json.dumps({k:v for k,v in result.items() if k!='hybrid'},indent=2))
