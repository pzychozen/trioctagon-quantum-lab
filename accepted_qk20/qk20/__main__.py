import argparse,json
from pathlib import Path
import numpy as np
from . import *
from .runtime import geometry,local_noise
p=argparse.ArgumentParser(description='QK20 hypothetical direct-control research simulator (no hardware backend)')
p.add_argument('circuit');p.add_argument('--noise',type=float,default=0.);p.add_argument('--seed',type=int,default=20261220);p.add_argument('--out')
a=p.parse_args();c=Circuit.load(a.circuit);rng=np.random.default_rng(a.seed)
logical=np.eye(2**c.qubits)[:,0];g=rng.normal(size=6**c.qubits)+1j*rng.normal(size=6**c.qubits);g/=np.linalg.norm(g)
initial=initialize(logical,c.qubits,g);intervals=[]
if a.noise:
    if c.qubits>2:raise SystemExit('Noisy full-coordinate execution is limited to two shells in this prototype.')
    terms=[]
    for j in range(c.qubits):
        z=rng.normal(size=(18,18))+1j*rng.normal(size=(18,18));h=geometry().twirl(z+z.conj().T);terms.append(a.noise*h/np.linalg.norm(h,2))
    intervals=[NoiseInterval(0,c.costs()['model_duration'],local_noise(terms,c.qubits))]
final,history=execute(initial,c,intervals);d=decode(final);expected=logical_execute(decode(initial)['logical'],c)
result=dict(backend='hypothetical_direct_group_algebra',circuit=c.name,noise_strength=a.noise,probabilities=d['probabilities'].tolist(),leakage=d['leakage'],norm_defect=d['norm_defect'],logical_error=float(np.linalg.norm(d['logical']-expected)),costs=c.costs(),history=history)
text=json.dumps(result,indent=2,allow_nan=False)+'\n'
if a.out:Path(a.out).write_text(text)
print(text)
