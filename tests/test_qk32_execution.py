import unittest,copy,json,tempfile
from pathlib import Path
import numpy as np
from numpy.testing import assert_allclose as eq
from lab.engine import rt
from lab.network import NetworkGate as G,NetworkSession,PURE,LOGICAL,GEOMETRIC
from lab.program import ProgramDocument
from lab.circuit_library import example,gates,duplicate_or_reverse
from lab.connections import RouteError,RoutingState
from lab.connection_examples import example as routed
from lab.computing.session import ScalableSession
from lab.gate_catalog import NEW,custom_matrix,describe
from test_qk32_math import compiled,reference

def run(d,backend=PURE):
    s=NetworkSession(d,backend)
    while s.index<len(s.doc.gates):s.step()
    return s
def scalable(d,device='CPU',path=None):
    s=ScalableSession(d,dict(device=device),state_path=path);s.queue()
    while s.position<len(s.current['gates']):s.step()
    return s
def restore_from(s,t,data):
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'vector.bin';s.state.read(0,s.state.size).tofile(p);t.restore(data,p)

class QK32Execution(unittest.TestCase):
    def test_components(self):
        for n in (1,2,3,4):
            d=example('QFT',n);u=np.eye(2**n,dtype=complex)
            for g in d.gates:
                for op in g.compile(n):u=rt.ideal_step(u,op,n,logical=True)
            x=np.arange(2**n);f=np.exp(2j*np.pi*x[:,None]*x/(2**n))/np.sqrt(2**n);phase=np.vdot(f,u)/(2**n);eq(u,phase*f,atol=1e-12)
            for g in gates('Inverse QFT',range(n)):
                for op in g.compile(n):u=rt.ideal_step(u,op,n,logical=True)
            eq(u,np.eye(2**n),atol=2e-12)
        for n in (2,3):
            s=run(example('Grover',n));self.assertGreater(abs(s.psi[-1])**2,.94)
        for phase in (0.,.25,.5,.75):
            s=run(example('Phase estimation',3,phase));expected=int(phase*4)*2+1;self.assertGreater(abs(s.psi[expected])**2,1-1e-12)
        for bits in range(4):
            d=example('Increment (2-bit)');d.initial=f'{bits:02b}';self.assertGreater(abs(run(d).psi[(bits+1)%4])**2,1-1e-12)
            d=example('Reversible half adder');d.initial=f'{bits:02b}0';a,b=bits>>1,bits&1;self.assertGreater(abs(run(d).psi[(a<<2)|((a^b)<<1)|(a&b)])**2,1-1e-12)
        for name in ('Teleportation','Sequential teleportation','Entanglement swapping','Bell','GHZ','Reversible Boolean AND'):self.assertAlmostEqual(np.linalg.norm(run(example(name)).psi),1)

    def test_reset_entangled_branches_and_channel(self):
        ensemble=np.zeros((4,4),complex)
        for outcome in ('0','1'):
            d=example('Bell');d.gates +=[G('Reset',(0,),key='r')];d.forced_outcomes={'r':outcome}
            for backend in (PURE,LOGICAL,GEOMETRIC):
                s=run(d,backend);rho=s.history[-1]['logical'];target=np.zeros(4);target[int(outcome)]=1;eq(rho,np.outer(target,target),atol=1e-11)
                self.assertAlmostEqual(s.history[-1]['branch_probability'],.5)
            ensemble+=.5*rho
            s=scalable(d);eq(s.state.reduced((0,)),[[1,0],[0,0]],atol=1e-12);self.assertAlmostEqual(s.branch_probability,.5);s.close()
        eq(ensemble,np.diag([.5,.5,0,0]),atol=1e-11)

    def test_routes_all_primitives_and_atomic_rejection(self):
        for kind in ('Basic','Core','Gap'):
            d=ProgramDocument.from_network(routed('Equivalent '+kind));d.gates=[G('H',(0,)),G('SWAP',(0,1))];s=run(d)
            self.assertEqual(len(s.routing.decisions),3)
            eq(abs(s.psi)**2,[.5,.5,0,0],atol=1e-12)
        d=ProgramDocument.from_network(routed('Opposite cyclic directions'));d.gates=[G('SWAP',(0,1))];s=run(d)
        self.assertEqual(len(s.routing.transitions),6)
        twice=copy.deepcopy(d);twice.gates.append(G('SWAP',(0,1)));twice=run(twice);self.assertEqual(len(twice.routing.decisions),6);self.assertEqual(len(twice.routing.transitions),12)
        d.connections[1].enabled=False;s=NetworkSession(d,PURE);before=s.psi.copy();policy=s.routing.snapshot()
        with self.assertRaises(RouteError):s.step()
        eq(s.psi,before,atol=0);self.assertEqual(s.routing.snapshot(),policy)
        self.assertEqual(s.routing.decisions[-1]['status'],'rejected')
        d=example('Reversible Boolean AND');d.initial='110';d.connections=[c for c in d.connections if {c.source,c.target}!={d.node_ids[0],d.node_ids[1]}];s=NetworkSession(d,PURE);before=s.psi.copy()
        with self.assertRaises(RouteError):s.step()
        eq(s.psi,before,atol=0)
        d=example('Reversible Boolean AND');d.initial='110';g=d.gates[0];g.routes={f'{a}-{b}':next(c.id for c in d.connections if {c.source,c.target}=={d.node_ids[a],d.node_ids[b]}) for a,b in ((0,1),(0,2),(1,2))};s=run(d);self.assertGreater(abs(s.psi[7])**2,1-1e-12)

    def test_custom_numeric_limits(self):
        rng=np.random.default_rng(34);u,_=np.linalg.qr(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)));pairs=np.stack((u.real,u.imag),axis=-1).tolist()
        d=example('Bell');d.gates+=[G('Custom',(1,0),matrix=pairs)];s=run(d);v=np.array([1,0,0,1])/np.sqrt(2);expected=rt.apply(v[:,None],u,(1,0),2,2)[:,0];eq(np.outer(s.psi,s.psi.conj()),np.outer(expected,expected.conj()),atol=1e-12)
        t=scalable(d);eq(np.outer(t.state.a,t.state.a.conj()),np.outer(expected,expected.conj()),atol=1e-12);t.close()
        with self.assertRaisesRegex(ValueError,'geometric'):run(d,GEOMETRIC)
        for bad in ([[[1,0]]],[[['__import__("os")',0],[0,0]],[[0,0],[1,0]]],[[[float('nan'),0],[0,0]],[[0,0],[1,0]]],np.zeros((4,4,2)).tolist()):
            with self.assertRaises((ValueError,TypeError)):G('Custom',(0,1),matrix=bad).compile(2)

    def test_persistence_v5_and_legacy_checkpoint(self):
        d=example('QFT',3);d.gates +=[G('Reset',(1,),key='r'),G('T',(2,),adjoint=True)];d.validate();self.assertEqual(d.external()['version'],5)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'c.json';d.save(p);d2=ProgramDocument.load(p);self.assertEqual(d.identity(),d2.identity())
        s=ScalableSession(d);s.queue();s.step();s.step();checkpoint=json.loads(json.dumps(s.checkpoint()));t=ScalableSession(d2);restore_from(s,t,checkpoint)
        while s.position<len(s.current['gates']):s.step();t.step()
        eq(s.state.a,t.state.a,atol=0);self.assertEqual(s.available,t.available);s.close();t.close()
        d=example('Bell');s=ScalableSession(d);s.queue();s.step();old=json.loads(json.dumps(s.checkpoint()))
        for g in old['current']['gates']:
            for k in ('phi','lam','adjoint','matrix','routes'):g.pop(k,None)
        t=ScalableSession(d);restore_from(s,t,old);s.step();t.step();eq(s.state.a,t.state.a,atol=0);s.close();t.close()

    def test_sequence_tools(self):
        d=example('QFT',3);dup=duplicate_or_reverse(d,range(len(d.gates)));self.assertEqual(len(dup.gates),2*len(d.gates));inv=duplicate_or_reverse(d,range(len(d.gates)),True);d.gates+=inv.gates
        for g in d.gates:g.operation_id=''
        s=run(d);self.assertGreater(abs(s.psi[0])**2,1-1e-12)
        d=example('Bell');d.gates+=[G('Reset',(0,),key='r')]
        with self.assertRaises(ValueError):duplicate_or_reverse(d,[2],True)

    def test_conditional_routes_and_reset_keys(self):
        from lab.network import Link
        d=example('Bell');d.gates=[G('H',(0,)),G('Reset',(0,),key='r'),G('Send',(0,1),key='r'),G('CH',(0,1),condition_key='r',condition_value=1)];d.classical_links=[Link(0,1,2.)]
        for outcome in ('0','1'):
            d.forced_outcomes={'r':outcome};d.validate();s=run(d);t=scalable(d)
            eq(np.outer(s.psi,s.psi.conj()),np.outer(t.state.a,t.state.a.conj()),atol=1e-12);self.assertEqual(bool(s.routing.decisions),outcome=='1');self.assertAlmostEqual(s.model_time,t.model_time);t.close()
        for kind in ('Send','Await','Disturb','Measure','Reset'):
            with self.assertRaises(ValueError):G(kind,(0,1) if kind=='Send' else (0,),adjoint=True).compile(2)

    def test_bound_duplicate_and_custom_inverse(self):
        from lab.program_examples import example as oldexample
        d=oldexample('Trainable rotation');dup=duplicate_or_reverse(d,[1]);self.assertEqual(len(dup.parameters_bindings['rotation']['targets']),2)
        d=example('Bell');u=np.array([[1,0],[0,1j]]);pairs=np.stack((u.real,u.imag),axis=-1).tolist();d.gates+=[G('Custom',(0,),matrix=pairs),G('Custom',(0,),matrix=pairs,adjoint=True)];s=run(d);eq(abs(s.psi)**2,[.5,0,0,.5],atol=1e-12)

if __name__=='__main__':unittest.main()
