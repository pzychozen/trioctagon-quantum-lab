"""Independent dense references, including phases on coherent control inputs."""
import sys,unittest
from pathlib import Path
P=Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
import numpy as np
from lab.engine import Gate,rt
from lab.gate_catalog import NEW,arity,adjoint

def reference(kind,theta=.37,phi=.21,lam=-.13):
    t=theta*np.pi;ph=phi*np.pi;la=lam*np.pi
    X=np.array([[0,1],[1,0]],complex);Y=np.array([[0,-1j],[1j,0]]);Z=np.diag([1,-1]);H=(X+Z)/np.sqrt(2)
    if kind=='U':return np.array([[np.cos(t/2),-np.exp(1j*la)*np.sin(t/2)],[np.exp(1j*ph)*np.sin(t/2),np.exp(1j*(ph+la))*np.cos(t/2)]])
    if kind in ('S','Sdg','T','Tdg','P'):return np.diag([1,np.exp(1j*{'S':np.pi/2,'Sdg':-np.pi/2,'T':np.pi/4,'Tdg':-np.pi/4}.get(kind,t))])
    if kind=='CP':return np.diag([1,1,1,np.exp(1j*t)])
    if kind in ('CH','CRx','CRy','CRz'):
        u=H if kind=='CH' else np.cos(t/2)*np.eye(2)-1j*np.sin(t/2)*{'CRx':X,'CRy':Y,'CRz':Z}[kind]
        result=np.eye(4,dtype=complex);result[2:,2:]=u;return result
    if kind=='SWAP':return np.eye(4)[:,[0,2,1,3]]
    if kind=='CCX':return np.eye(8)[:,[0,1,2,3,4,5,7,6]]
    if kind=='CSWAP':return np.eye(8)[:,[0,1,2,3,4,6,5,7]]
    if kind=='CCZ':return np.diag([1]*7+[-1])
    raise ValueError(kind)

def compiled(g,n):
    result=np.eye(1<<n,dtype=complex)
    for o in g.compile(n):result=rt.ideal_step(result,o,n,logical=True)
    return result

class CatalogueMath(unittest.TestCase):
    def test_all_columns_and_complex_entangled_inputs(self):
        rng=np.random.default_rng(3201)
        for kind in NEW:
            if kind in ('Custom','Reset'):continue
            n=arity(kind);g=Gate(kind,tuple(range(n)),.37,phi=.21 if kind=='U' else 0.,lam=-.13 if kind=='U' else 0.)
            a=compiled(g,n);b=reference(kind);phase=np.vdot(b,a)/(1<<n)
            with self.subTest(kind=kind):
                self.assertAlmostEqual(abs(phase),1,places=12);np.testing.assert_allclose(a,phase*b,atol=2e-14)
                for _ in range(4):
                    psi=rng.normal(size=1<<n)+1j*rng.normal(size=1<<n);psi/=np.linalg.norm(psi)
                    np.testing.assert_allclose(a@psi,phase*b@psi,atol=2e-14)
                np.testing.assert_allclose(compiled(adjoint(g),n)@a,np.eye(1<<n),atol=3e-14)
    def test_controlled_phase_is_not_controlled_rz(self):
        a=reference('CP');b=reference('CRz');self.assertGreater(np.linalg.norm(a-b),.1)
    def test_nonunitary_adjoint_rejected(self):
        for name in ('Reset','Measure','Send','Await','Wait'):
            with self.assertRaises(ValueError):adjoint(Gate(name,(0,)))

if __name__=='__main__':unittest.main(verbosity=2)
