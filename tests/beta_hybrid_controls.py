import sys,pathlib,copy,tempfile
P=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(P))
import numpy as np
from observatory.examples import hybrid_example,NAMES
from observatory.hybrid import HybridSession
from observatory.storage import json_write,save_pack,load_pack
rows=[]
def ket(t,p):return np.array([np.cos(t*np.pi/2),np.exp(1j*p*np.pi)*np.sin(t*np.pi/2)])
for sign in ('positive','negative','zero'):
 for manual in (None,'positive','negative'):
  h=HybridSession(hybrid_example(NAMES[0],sign=sign,manual=manual));h.run();selected=manual or sign;target={'positive':1,'negative':2,'zero':0}[selected];v=ket(.37,.23);f=float(np.real(v.conj()@h.quantum.reduced((target,))@v));assert abs(f-1)<1e-12;rows.append(dict(test='H1 route preserves arbitrary amplitudes/phase',sign=sign,manual=manual,target=target,fidelity=f));h.close()
for sign in ('positive','negative'):
 corrected=[];uncorrected=[]
 for branch in ('00','01','10','11'):
  for correction in (False,True):
   cpu=HybridSession(hybrid_example(NAMES[1],sign=sign,branch=branch,corrected=correction));gpu=HybridSession(cpu.document,'GPU','GPU');cpu.run();gpu.run();np.testing.assert_allclose(cpu.quantum.state.read(0,16),gpu.quantum.state.read(0,16),atol=1e-12);q=cpu.spec['teleport_destination'][cpu.selected];rho=cpu.quantum.reduced((q,));prob=cpu.quantum.branch_probability;assert abs(prob-.25)<1e-12;(corrected if correction else uncorrected).append(prob*rho);rows.append(dict(test='H2 controlled branch',sign=sign,branch=branch,corrected=correction,fidelity=cpu.diagnostics()['teleportation_fidelity'],probability=prob));cpu.close();gpu.close()
 v=ket(.63,.29);np.testing.assert_allclose(sum(corrected),np.outer(v,v.conj()),atol=1e-12);np.testing.assert_allclose(sum(uncorrected),np.eye(2)/2,atol=1e-12);rows.append(dict(test='H2 corrected vs uncorrected probability-weighted ensembles',sign=sign,passed=True))
d=hybrid_example(NAMES[1],disconnected=True,branch='00');h=HybridSession(d);h.run();rows.append(dict(test='disconnected control',fidelity=h.diagnostics()['teleportation_fidelity'],skipped=sum(any(x.get('kind')=='disconnected_control_skip' for x in e.get('events',[])) for e in h.events)));assert rows[-1]['skipped']>=2;h.close()
d=hybrid_example(NAMES[2]);d['hybrid']['bridges'].append(dict(kind='observable_native',output='z',target='K0',endpoint='C',delay=2,gain=.2,strength=.4,policy='simulator-inspection'));h=HybridSession(d);h.run();assert any(e['kind']=='observable_native' for e in h.events);rows.append(dict(test='explicit simulator observable policy',passed=True));h.close()
bad=copy.deepcopy(d);bad['hybrid']['bridges'][-1].pop('policy')
try:HybridSession(bad)
except ValueError:rows.append(dict(test='unlabelled state inspection rejected',passed=True))
else:raise AssertionError('Unlabelled simulator access accepted')
# Pause after a Send: a future classical delivery must remain pending.
h=HybridSession(hybrid_example(NAMES[1],branch='11'))
while not h.quantum.pending:h.step()
assert h.quantum.pending
with tempfile.TemporaryDirectory() as tmp:
 p=pathlib.Path(tmp)/'pending.qka';save_pack(p,h.checkpoint());r=HybridSession.restore(load_pack(p));assert r.quantum.pending==h.quantum.pending;h.run();r.run();np.testing.assert_array_equal(h.quantum.state.read(0,16),r.quantum.state.read(0,16));rows.append(dict(test='pending classical message continuation',passed=True))
h.close();r.close();json_write(P/'results'/'HYBRID_CONTROLS.json',dict(passed=True,checks=rows));print('Hybrid controls passed:',len(rows),flush=True)
